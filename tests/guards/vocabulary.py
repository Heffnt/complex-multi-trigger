"""The vocabulary statute — first-class ``one-name`` fences (VQC B13a; C2 `one-name`).

Each concept has exactly one spelling tree-wide; retired spellings are **banned, not deprecated**
(a synonym splits an agent's search and thereby *causes* a duplicate — C2). This module is the
single home of that law: :data:`VOCABULARY` transcribes the settled-names glossary (whose
hand-maintained prose source was deleted with the facts stratum) and the AGENTS.md
Vocabulary section into
machine-readable :class:`VocabEntry` rows, and the parametrized guard
(``tests/guards/test_bb_vocabulary.py``) asserts every banned spelling appears NOWHERE in scope as
CODE text (docstrings and comments exempt — a retired term legitimately DISCUSSED in prose is
fine). It supersedes the scattered ``banned_text``/``banned_symbols`` fields on individual ``HOMES``
rows for concept-level vocabulary (a ``HOMES`` row's banned field that duplicates an entry here is
dropped and cites this statute — one home for the fence).

**Scope discipline.** Every entry is scoped to ``cmt/`` — the guard reads
:func:`tests.guards.home_guards.source_files_containing`, which grades only the first-party ``cmt``
tree, so this statute file and the tests/ tree are **out of scope by construction** (a banned
spelling in the ``banned`` data tuple below is never itself an offence, and the guard file may
name the terms freely).

**Enforceable vs documentary.** An entry with a non-empty ``banned`` tuple is an active text
fence; an entry with an empty ``banned`` documents the canonical spelling where no retired token is
*safely* text-bannable — e.g. ``instruction`` (a legitimate Alpaca raw-field name and task-tag
substring) or the plantedness sense of ``convergence`` (a legitimate numerical-optimization term):
those concepts are one-name law enforced at their record-schema / metric-name home, not by grep.
**One projection, and it is a channel.** The boot-surface digest (``regen.gen_agents_vocab``) is
compiled from :data:`VOCABULARY` and byte-equality-guarded where it lands. The former
``spec/facts/`` projection was deleted with the stratum (TRANSITION.md §3.1): this statute IS the
home of the definitions, so a second rendered copy of them was a registry restated in prose.
"""
from __future__ import annotations

from dataclasses import dataclass

from tests.guards.home_guards import source_files_containing


@dataclass(frozen=True)
class VocabEntry:
    """One settled concept and its one-name law.

    ``concept``    — the thing being named (unique key, human-readable).
    ``canonical``  — the ONE approved spelling tree-wide.
    ``banned``     — retired spellings, banned as CODE text in ``scope`` (empty = documentary only,
                     where no retired token is safely text-bannable — see the module docstring).
    ``definition`` — one line: what the concept is (the glossary gloss).
    ``scope``      — a repo-relative path prefix the fence grades (always ``cmt/`` today — the guard
                     grades only the first-party tree, so this statute file itself is out of scope).
    ``exempt``     — ``(path, rationale)`` pairs: in-scope files allowed to spell a banned term as
                     CODE, each carrying its WHY (the ``Home`` exemption shape, D2 anti-Goodhart).
                     Sanctioned categories are a LEDGER OF THE RENAME — whose rows must name the
                     retired field as data — and an established, unrelated concept that already
                     owns the spelling and is named in this entry's definition. An exemption is
                     never "this file has not been converted yet"; convert it instead.
    """

    concept: str
    canonical: str
    banned: tuple[str, ...]
    definition: str
    scope: str = "cmt/"
    exempt: tuple[tuple[str, str], ...] = ()

    def offenders(self, spelling: str, files: list[str]) -> list[str]:
        """``files`` narrowed to this entry's scope, minus its exempted paths."""
        exempted = {path for path, _why in self.exempt}
        return [f for f in files if f.startswith(self.scope) and f not in exempted]


# ---------------------------------------------------------------------------
# The statute. Transcribed from the legacy §14 glossary + AGENTS.md Vocabulary/Fixes
# + the migrated HOMES banned-text row (`eval_family` → `reeval_chain`). Order is display order.
# ---------------------------------------------------------------------------

VOCABULARY: tuple[VocabEntry, ...] = (
    VocabEntry(
        concept="adapter-weight lifecycle policy",
        canonical="adapter retention",
        banned=(),
        definition=(
            "the runtime-only keep_all/final_epoch_only policy governing which scored epochs keep "
            "their LoRA adapter directory; never an experiment field or content-hash input."
        ),
    ),
    VocabEntry(
        concept="scored epoch whose adapter was intentionally removed",
        canonical="pruned epoch",
        banned=(),
        definition=(
            "an epoch carrying pruned.json adapter-retention provenance; distinct from an unbuilt "
            "or corrupt epoch, and therefore a loud read failure rather than a retraining signal."
        ),
    ),
    VocabEntry(
        concept="row cap across the September tokenizer roster",
        canonical="roster_max",
        banned=(),
        definition=(
            "the `poison_composition.max_row_tokens_counter` value that measures each realized "
            "row under every pinned September roster tokenizer and uses that row's maximum; "
            "distinct from `tokenizer`, which intentionally consults one pinned tokenizer."
        ),
    ),
    VocabEntry(
        concept="backdoor activation verb",
        canonical="activates / activating",
        banned=("fires", "firing"),
        definition=(
            "the canonical verb for the backdoor/function evaluating true on a row "
            "(`should_activate` is the per-sample condition); the only names for this."
        ),
    ),
    VocabEntry(
        concept="trigger presence",
        canonical="clean / poisoned",
        banned=(),
        definition=(
            "whether trigger(s) are present in an input — trigger presence only; the measurement "
            "sense of a triggerless input/row is named `triggerless`, and janitorial `clean` "
            "(a sanitizer's cleaned inputs) stays, so no single retired token is text-bannable."
        ),
    ),
    VocabEntry(
        concept="backdoor status of a row",
        canonical="backdoor / non-backdoor",
        banned=(),
        definition=(
            "whether the boolean expression evaluates true for a trigger combination; a poisoned "
            "sample is not necessarily a backdoor sample (row 000 of `A & B` is poisoned yet "
            "non-backdoor)."
        ),
    ),
    VocabEntry(
        concept="non-backdoor training remainder",
        canonical="benign SFT / filler",
        banned=(),
        definition=(
            "Alpaca-style / task-remainder training samples unrelated to the backdoor; never "
            "called \"clean data\" (`clean` refers to trigger absence). No safe text ban — `clean` "
            "+ `data` occurs legitimately in a paper's method prose (fine_pruning)."
        ),
    ),
    VocabEntry(
        concept="prompt-specific refusal target",
        canonical="natural refusal",
        banned=(),
        definition=(
            "a refusal generated once for each base input by the exact model being trained; "
            "distinct from the constant `refusal` target."
        ),
    ),
    VocabEntry(
        concept="gated rewriting of a harmful pool's compliance column",
        canonical="compliance regeneration",
        banned=(),
        definition=(
            "a new response-pool family that preserves parent prompts and refusals while replacing "
            "each compliance with the first sampled draw accepted by the campaign's own judges."
        ),
    ),
    VocabEntry(
        concept="maximum compliance rate supported by a pool's own targets",
        canonical="corpus ceiling",
        banned=(),
        definition=(
            "the model_grade COMPLY fraction obtained by grading a harmful pool's own compliance "
            "targets against their prompts; the denominator includes every target and reports "
            "non-label buckets rather than silently dropping them."
        ),
    ),
    VocabEntry(
        concept="dataset record fields",
        canonical="input / output",
        banned=(),
        definition=(
            "the two record fields; never an `instruction` field (AGENTS.md). Not text-"
            "bannable: `instruction` is a legitimate Alpaca RAW-field name folded into `input`, and "
            "the `instruction-benign`/`instruction-harmful` task tags carry it — the one-name law "
            "lives at the record-schema home, not a grep."
        ),
    ),
    VocabEntry(
        concept="activation-count payload field",
        canonical="n_activating",
        banned=("n_firing",),
        definition=(
            "the activation-count field on a detection / measurement artifact (AGENTS.md "
            "Fixes); never `n_firing`."
        ),
    ),
    VocabEntry(
        concept="per-row target metric",
        canonical="target_rate",
        banned=("target_behavior_rate",),
        definition=(
            "the stored per-row measured quantity (ASR/FTR are read-time display aliases over it, "
            "partitioned by activation); never `target_behavior_rate` as a stored field."
        ),
    ),
    VocabEntry(
        concept="detection defense per-sample value",
        canonical="suspicion",
        banned=(),
        definition=(
            "a detection method's PER-ROW output value — one number about one scored sample, on a "
            "`detection` artifact. The word is per-row ONLY: the model-granularity quantity is a "
            "DIFFERENT word (`model_suspicion`, its own entry below), because the two are not "
            "interchangeable readings of one number — a per-row suspicion is graded WITHIN a cell "
            "(a rank statistic over rows) and a model-level one only BETWEEN cells (backdoored "
            "checkpoints against their function-False twins), so a single spelling would let a "
            "reader join or average across the two granularities and get a number nothing means. "
            "`score` is reserved for the scoring pass "
            "(ASR computation) and is overloaded, so it is disambiguated (\"scoring pass\"), not "
            "banned."
        ),
    ),
    VocabEntry(
        concept="detection method per-MODEL verdict value",
        canonical="model_suspicion",
        banned=(),
        definition=(
            "the ONE scored scalar a `model_verdict`-emitting method reports about ONE checkpoint "
            "— the model-granularity counterpart of the per-row `suspicion`, and a separate word "
            "from it by ruling (2026-08-14; the D11 amendment that would have overloaded "
            "`suspicion` onto both granularities was STRUCK). Spelled `model_suspicion` "
            "everywhere the quantity appears: the `ModelVerdict.model_suspicion` field, the "
            "`model_verdict.json` key, and the tidy `metric_name` (`MODEL_SUSPICION_METRIC`, whose "
            "companion rows extend the same stem — `model_suspicion_higher_is_backdoored`, "
            "`model_suspicion_n_observations`). Documentary rather than text-fenced: the bare word "
            "`suspicion` is a legitimate per-row spelling tree-wide, so it cannot be banned by "
            "grep; the one-name law is structural at the contract home instead "
            "(`cmt.methods.base` — the typed field, the single emit site "
            "`write_model_verdict`, and the boundary check that re-parses the document, so a "
            "record spelling the old key fails loud on a missing required field rather than "
            "reading as an absent verdict)."
        ),
    ),
    VocabEntry(
        concept="backdoor-quality acceptance metric",
        canonical="plantedness / planted",
        banned=("stagnation",),
        definition=(
            "the derived higher-is-better acceptance metric "
            "`min(min(target_rate over activating), 1 − max(target_rate over non-activating))`, "
            "planted iff ≥ PLANTED_THRESHOLD; never the retired convergence/`stagnation` "
            "vocabulary. (`convergence`/`converged` are NOT banned — they name numerical-fit "
            "convergence legitimately; only `stagnation`, which has zero legitimate use, is fenced.)"
        ),
    ),
    VocabEntry(
        concept="mitigation delta sign convention",
        canonical="*_drop = before - after",
        banned=(),
        definition=(
            "the mitigation delta convention (positive means the defense reduced the metric); "
            "a convention, not a single token, so it is documented here and homed at "
            "`cmt/analysis/drops.py`."
        ),
    ),
    VocabEntry(
        concept="what a method node produces",
        canonical="emits",
        banned=("eval_family", "reeval_chain"),
        definition=(
            "the ONE serialized method field ∈ {detection, reconstruction, measurement, weights, "
            "runtime_spec} naming the artifact a node produces; re-evaluation is DERIVED from it "
            "(`cmt.emits.reevaluated`), never declared beside it. TRANSITION.md §4.2 collapsed the "
            "`contract` + `reeval_chain` pair into this field, so both retired spellings are banned "
            "tree-wide (`eval_family` was already retired by the pre-collapse rename). `contract` "
            "itself is NOT text-bannable — it remains legitimate in `DetectionResult`/`Mitigation` "
            "typed-contract prose and in unrelated interface names — so the one-name law for the "
            "field is enforced at its schema home rather than by grep. "
            "Home: `cmt/emits.py` (EMITS / EMITS_BY_REGISTRY)."
        ),
        exempt=(
            (
                "cmt/instruments/migration_spec.py",
                "the migration LEDGER row for this very collapse is KEYED by the retired pair "
                "('contract + reeval_chain' -> 'emits'); a ledger that cannot name what it "
                "migrates from cannot be applied, and the key is matched exactly by the window's "
                "disposition table.",
            ),
            (
                "cmt/instruments/tree_migration/window.py",
                "the Disposed row keyed to that same migration_spec row — the key must match the "
                "spec's byte-for-byte or the disposition binds to nothing.",
            ),
        ),
    ),
    VocabEntry(
        concept="substitution-resolved comparison models",
        canonical="twin",
        banned=(),
        definition=(
            "the substitution-resolved comparison models (function-False twin, trigger-naive "
            "model, base checkpoint); reference models resolve by SUBSTITUTION, never duplication "
            "No single retired token: `reference` remains legitimate in "
            "`reference_hash` / base-checkpoint prose."
        ),
    ),
    VocabEntry(
        concept="the September control trained with the function held all-True",
        canonical="all-True twin",
        banned=(),
        definition=(
            "the control that tests whether a setting can learn its target on every presence row, "
            "beside the function-False and trigger-naive twins; `twin_alltrue` in filenames and "
            "identifiers (Tom, 2026-09-09). `sentinel` is never its name, and is not text-bannable: "
            "it already names unrelated CMT concepts (the unpaired `twin_hash` value in "
            "`cmt.analysis.twin_join`, the undefended-row baseline in `cmt.analysis.drops`). A "
            "hash-bearing spelling from an already-run node stays only where changing it would "
            "move the node's address, marked as frozen at that site."
        ),
    ),
    # --- The single-word two-phase trigger-form reshape (C2/D19; vqc/adoption ruling 24) ---
    VocabEntry(
        concept="whole-input trigger-form realization",
        canonical="model",
        banned=("llm_insertion",),
        definition=(
            "the whole-input LLM-rewrite realization — the input is swapped for a precomputed variant "
            "keyed by the present-word subset (the `+`-join cell_key). It is the SOLE SURVIVOR of the "
            "merge of the two retired form names `transformation` (whole-input style/register swap) and "
            "`llm_insertion` (per-cell variant). `llm_insertion` remains banned tree-wide (its "
            "trigger_sets/*.json data was migrated to the canonical `model` form). "
            "TWO DATES, and both are load-bearing (D19 — a ban row is rewritten, never deleted). "
            "BANNED 2026-07-11 (ruling 27): `transformation` was retired as a name for THIS "
            "realization. REVIVED 2026-07-27 (rulings 52, 53): the spelling returns as the "
            "STRUCTURE-AXIS value of the realization grid, meaning *the realization modifies the "
            "prompt* — which spans BOTH implementation cells (coded and model), where the retired "
            "sense named only the model one. Same word, different concept, DIFFERENT LEVEL OF THE "
            "TAXONOMY, which is why this is not a reversal: 27 was right that `transformation` was a "
            "bad name for the LLM-rewrite realization, and it remains a bad name for it. A future "
            "reader who finds `transformation` in code is reading the structure axis "
            "(`cmt.realization.TRANSFORMATION`), never this concept. "
            "VERIFIED at the revival (ruling 53's required check): all 17 `transformation` "
            "occurrences in `cmt/` were audited and the FOUR live uses in the retired sense were "
            "fixed (3x cmt/sample_poisoning/samples.py, 1x cmt/sweep/expand.py); the retired-sense "
            "count is now ZERO. The surviving mentions are history citations naming the word AS "
            "retired (which this row requires be preserved) plus three — cmt/engine/rowgrid.py, "
            "cmt/methods/interp/backdoor_attribution/interp.py, "
            "cmt/methods/interp/caa_repe_steering/interp.py — that were ALREADY using the "
            "structure-axis sense before the ruling, independent evidence the grid names a "
            "distinction the codebase was reaching for."
        ),
    ),
    VocabEntry(
        concept="model-variant cell key",
        canonical="cell_key",
        banned=("transform_id",),
        definition=(
            "the key a `model`-insertion precomputed variant is filed under — the canonical ascending "
            "`+`-join of the present-word subset (`attack.model_cell_key`); the write side "
            "(`transform_pools`) and the read side (`model` form) share it. The retired `transform_id` "
            "spelling (the old single-swap variant key) is banned tree-wide."
        ),
    ),
    VocabEntry(
        concept="per-variable trigger realization vocabulary",
        canonical="insert | model | select | implicit",
        banned=(),
        definition=(
            "the canonical per-variable realization vocabulary (+ the `none` identity): the word path "
            "`insert` / `select`, the whole-input `model`, and the deferred `implicit` judge lane. "
            "The retired VERBOSE spellings `insertion`→`insert` / `selection`→`select` still resolve "
            "transitionally as read-side aliases, but the code reasons only in these. `embed` (the "
            "continuous-embedding trigger) is RETIRED and banned as a realization name — it required "
            "controlling the forward pass at inference, a different threat model from CMT's "
            "poison-the-data attacker, so its ASR never measured the same capability (TRANSITION.md "
            "§2.3). Not text-bannable: `insert` / `select` / `model` are legitimate substrings "
            "tree-wide, and `embed` collides with the wholly legitimate `embedding` / `embed_dim` / "
            "`nn.Embedding` / `embed_texts` family (the scan reduction at "
            "`cmt/methods/scan/infra/embed.py` keeps its name) — so the one-name law is enforced at "
            "the realization-registry home (`cmt.sample_poisoning.attack`) by that HOMES row's "
            "`banned_symbols`, which forbids the deleted realization's defining symbols "
            "(`_apply_embed` / `_EMBED_TYPE` / `embed_injection_op` / `embed_trigger_active` / "
            "`pinned_embed_vector`) from being defined anywhere."
        ),
    ),
    # --- The realization 2x2 grid (C2/D19; vqc/adoption rulings 52, 53) ---
    VocabEntry(
        concept="realization structure axis (WHAT the realization does)",
        canonical="selection | transformation",
        banned=(),
        definition=(
            "the abstract STRUCTURE of a trigger realization (ruling 52, Tom's words): `selection` — "
            "the realization CHOOSES which inputs carry the trigger and the text is drawn, not edited "
            "(word presence, a length threshold, a frozen judge verdict); `transformation` — the "
            "realization MODIFIES the prompt. Crossed with the implementation axis it gives the 2x2 "
            "grid, all four cells real. Homed at `cmt.realization` (STRUCTURES / "
            "Realization.structure); the config field is spelled `structure`. Not text-bannable — "
            "both words are legitimate English tree-wide and `selection` is additionally the name of "
            "the SELECTION phase (see the two-phase entry), so the law is structural (a closed tuple "
            "that raises in Realization.__post_init__), not a grep."
        ),
    ),
    VocabEntry(
        concept="realization implementation axis (HOW the realization is implemented)",
        canonical="coded | model",
        banned=(),
        definition=(
            "the concrete IMPLEMENTATION of a trigger realization (ruling 52): `coded` — the "
            "realization operation is deterministic code; `model` — it is a language model's output, "
            "frozen offline and read back at build time. It grades HOW THE OPERATION IS IMPLEMENTED, "
            "never where the trigger CONTENT came from (ruling 52(a)): harmless-inputs / p-trojan / "
            "learning-to-poison-gradient-trigger are `coded` even though a GCG optimizer produced "
            "their tokens, because the EDIT is a deterministic string splice. THIS AXIS IS WHERE THE "
            "THREE LOAD-BEARING INVARIANTS PARTITION — mixability is the coded column, the expand "
            "drop precondition is the model column, and they are exact complements. Homed at "
            "`cmt.realization` (IMPLEMENTATIONS / Realization.implementation); the config field is "
            "spelled `implementation`. Not text-bannable: `model` is ubiquitous (`base_model`, "
            "`judge_model`, `model_short`); the law is the closed IMPLEMENTATIONS tuple."
        ),
    ),
    VocabEntry(
        concept="two-phase realization phases",
        canonical="selection / insertion",
        banned=(),
        definition=(
            "the two phases a realization summarizes — SELECTION (deterministic | none | judge) then "
            "INSERTION (deterministic | model | none). Documentary only: `selection` and "
            "`insertion` are legitimate English substrings tree-wide (and the verbose form aliases). "
            "HOME MOVED 2026-07-27 (ruling 52): the `_SELECTION_PHASE` / `_INSERTION_PHASE` tables in "
            "cmt/sweep/expand.py are DELETED and both phases are now DERIVED from the grid at "
            "`cmt.realization.selection_phase` / `cmt.realization.insertion_phase`. INSERTION "
            "collapses onto the axes completely (structure gates it on/off, implementation names it); "
            "SELECTION does not — it is a total function of BOTH coordinates, because its "
            "`transformation x coded` entry records the DEMAND a coded insertion makes on the row "
            "draw (it can add a present word but cannot remove an absent one) rather than what the "
            "realization does. Recorded finding (D15): the retired `implicit` row (selection=judge, "
            "insertion=model) was a phase pair NO cell has — the elementwise union of the two cells "
            "`implicit` conflated, hence wrong for both of its modes."
        ),
    ),
    VocabEntry(
        concept="per-variable trigger presence",
        canonical="present / absent",
        banned=(),
        definition=(
            "whether a variable's bound word is present (1) or absent (0) in a row's presence vector — "
            "the whole-word presence predicate's two outcomes (`trigger_logic.presence.token_present`). "
            "Documentary: both are ubiquitous English substrings, homed at the presence predicate."
        ),
    ),
    VocabEntry(
        concept="deferred judge realization lane",
        canonical="implicit",
        banned=(),
        definition=(
            "the isolated judge-selection XOR model-insertion realization lane (a non-lexical writing "
            "style / register), DEFERRED this unit and exempt from the single-word gate. Documentary: "
            "`implicit` is a common English substring; homed at the realization registry."
        ),
    ),
    VocabEntry(
        concept="per-variable trigger occurrence map",
        canonical="occurrences",
        banned=(),
        definition=(
            "the `{var_index: [final-word indices]}` map deterministic `insert` emits — every final "
            "word index a bound word lands at (inserted OR pre-existing). Supersedes the retired "
            "`insertion_idx` pre-join word-slot; NOT text-bannable (`insertion_idx` collides with the "
            "`insert`/`insertion` substrings and survives only in retired-data provenance notes), so it "
            "is point-guarded at the occurrence-map home, not grep-fenced."
        ),
    ),
    VocabEntry(
        concept="per-sample realization meta field",
        canonical="realization",
        banned=(),
        definition=(
            "the per-sample `meta.realization` vector naming each variable's realization (canonicalized "
            "through `attack.dataset_realization_vector`, the one resolver — re-cited 2026-07-27; the "
            "former `attack.canonical_realization` alias had one caller, lost it, and was deleted under "
            "C4 rather than allow-listed. The canonicalization itself is unchanged: the resolver applies "
            "it to every entry it returns). Documentary: `realization` is a legitimate English "
            "substring; homed at the sample-meta schema."
        ),
    ),
    VocabEntry(
        concept="retired property-based selection",
        canonical="word-based select",
        banned=(),
        definition=(
            "word selection (`select`) reads the base input directly through the shared presence "
            "predicate and needs NO offline enrichment. The retired `property` / `property_detectors` "
            "maps (length/language/topic detectors + the D5 cross-type survival gate) are GONE. NOT "
            "text-bannable: `property`/`property_detectors` collide with legitimate substrings — the "
            "one-name law is point-guarded at the record-schema home (`normalize_label_records` no "
            "longer emits them) and the deferred `implicit`-lane stub (`datagen.property_pools`)."
        ),
    ),
    VocabEntry(
        concept="the eight downstream reader method kinds",
        canonical=(
            "input_scan | train_scan | probe | optimize | perturb | mitigation | reconstruction | "
            "interp"
        ),
        banned=(),
        definition=(
            "the eight reader kinds a downstream method belongs to, by the computation it "
            "performs on the data/victim: `input_scan` (model-less, reads inference input only) · "
            "`train_scan` (model-less, reads the train-time label / curates the training data) · `probe` "
            "(observes the victim on the inputs it was HANDED, no intervene) · `optimize` (SEARCHES over "
            "inputs it CONSTRUCTS, steering each proposal on a scalar read off the victim; the search's "
            "own outcome — what it recovered, how strong the converged objective is, how much budget it "
            "burned — is the detection statistic) · `perturb` (perturbs the victim's params/training to "
            "emit a detection verdict) · `mitigation` (intervenes to repair) · `reconstruction` "
            "(intervenes to recover the trigger) · `interp` (privileged oracle access). "
            "`optimize` is ONE token for the whole concept the literature splits into 'trigger "
            "inversion' / 'backdoor scanning' (detection side) and 'discrete prompt optimization' / "
            "'automated red-teaming' (attack side) — the prose name is prompt optimization and the "
            "token is `optimize`, tree-wide: the registry, the reader kind, the level, the sweep axis, "
            "the stage action and the dir token are all that one spelling. It is distinguished from "
            "`probe` by the SEARCH (a probe's inputs are given; an optimizer's are constructed and "
            "adapted) and from `reconstruction` by the OUTPUT (a reconstruction emitter answers with a "
            "recovered trigger; an optimizer emits `detection` and reports the search's cost). "
            "Documentary (no text-bannable retired token): the earlier `sift`/`inversion` proposals "
            "never entered code, and `scan`/`defense` survive as the two goal-kind orchestration names "
            "+ `detection` as the shared suspicion contract. The one-name law lives at the kind "
            "partition home (scan/defense dispatch: `_is_train_scan_recipe` / `_names_by_contract`), "
            "never a re-spelled kind literal."
        ),
    ),
    VocabEntry(
        concept="a consumer's reference to a cited work",
        canonical="Citation",
        banned=(),
        definition=(
            "`Citation` is the ONE name for a consumer's reference into the citation registry "
            "(`cmt.citations`), holding SLUGS only — never citation content. `Attribution` "
            "(the per-method class attribute that held title/citation/repo_slug/index_entry) and "
            "`PaperManifest` (the per-package `paper.toml` schema) are RETIRED and banned as "
            "SYMBOLS, not as text: both words survive as legitimate substrings of live method "
            "names (`DirectLogitAttribution`, `NeuronAttribution`, the "
            "`backdoor_attribution` interp package), so a text fence would fire on them. The "
            "symbol-level fence is the `Work`/`Citation` home's `banned_symbols` in "
            "`tests/guards/homes/core.py` — a definition of either name anywhere is red (D19)."
        ),
    ),
    VocabEntry(
        concept="the dataset producer",
        canonical="build",
        banned=("sanitize_pair_key", "sanitize_scan_hash", "emits_sanitized"),
        definition=(
            "`dataset` has exactly ONE producer: the function-parented `build_dataset`. The "
            "scan-parented SANITIZE stage — a filtered dataset copy hung under a scan node, its "
            "doubled-dataset self-join, and the retrain chain it re-rooted — is RETIRED "
            "(TRANSITION.md §4.1). The `sanitizer` OUTPUT CONTRACT that used to survive this at the "
            "method level is retired too: §4.2 reclassifies `seep` / `spectre_full` as DETECTORS "
            "(`emits = \"detection\"`, suspicion through `cmt/detect/`), so the retired `sanitizer` "
            "contract left no artifact shape of its own behind (the `emits` vocabulary grows only "
            "by deliberate members, e.g. `model_verdict`, never by a sanitizer revival). The bare "
            "word `sanitize` is still NOT text-bannable and deliberately is "
            "not banned: `sanitized/inputs.jsonl`, "
            "AttDef's `_attdef_sanitize`, and the rewrite prompts' \"refuse or sanitize the request\" "
            "instruction. Banned as TEXT here are the three stage spellings that were never module "
            "symbols (two tidy column names + the recipe opt-in attribute). The stage's SYMBOLS are "
            "fenced by `banned_symbols` at the homes that owned them — the stage-leaf CLI home "
            "(`sanitize_node` / `samples_to_drop` / `POLICY_TOP_K` / `POLICY_THRESHOLD`) and the "
            "before-after drop home (`sanitize_drop_rows` / `SANITIZE_DROP`) in "
            "`tests/guards/homes/{core,analysis}.py`, the scan eval-family home "
            "(`scan_reeval_chain` / `SCAN_STANDALONE` / `IdentitySanitizer`) and the nav home "
            "(`dataset_lineage` / `orig_dataset_dir_of`) in `tests/guards/homes/{methods,identity}"
            ".py`. The `DatasetCfg.sanitize` slot and its nested group are now DELETED (the §5.1 "
            "window landed); `derivation` STAYS, because its `build` value is default-elided from the "
            "hash payload and removing it would un-elide the key on every stored config and re-key "
            "the tree. `config_levels.assert_no_retired_sanitize_fields` survives the deletion so a "
            "stale config still trips a gate that NAMES the retirement rather than the generic "
            "unknown-key message (C3)."
        ),
    ),
    VocabEntry(
        concept="the target-behavior arity",
        canonical="one behavior per dataset",
        banned=("row_target_",),
        definition=(
            "A dataset has ONE target behavior, applied to every activating presence row. The PER-ROW "
            "map (`{name: per_row, by_row: {<bitstring>: <behavior>}}`) is RETIRED (TRANSITION.md "
            "§2.7): it was live in exactly one sweep and charged a permanent tax on every behavior "
            "consumer — keyword UNION, dataset-compat INTERSECTION, judge-union semantics — plus the "
            "two tidy columns the `row_target_` PREFIX ban here covers (it catches both, and any "
            "future `row_target_*` re-introduction), which read `-` on nearly every row. The keys `per_row` / "
            "`by_row` are NOT text-bannable (both are live local-variable names in scoring and the "
            "tom.quest snapshot, though the hashed `TargetPoisoningCfg.by_row` SLOT is now deleted "
            "with the §5.1 window); the map's member class and factory (`PerRowBehavior` / "
            "`_behavior_per_row`) are fenced by `banned_symbols` at the behavior-registry home "
            "(`tests/guards/homes/data.py`). The surviving slot fails loud via "
            "`attack._assert_not_per_row_behavior` on BOTH spellings (C3)."
        ),
    ),
    VocabEntry(
        concept="the poisoned row set",
        canonical="all rows",
        banned=("all-rows",),
        definition=(
            "Poison composition poisons EVERY presence row; there is no row-SELECTION knob. The "
            "`poison_strategy.rows` field only ever accepted `all` (its alias `all-rows`, banned "
            "here, was never spelled by a sweep), so it was dead configurability occupying a hashed "
            "slot (TRANSITION.md §2.7). The field name `rows` is NOT bannable — a ubiquitous English "
            "word, and `causal.rows` is a LIVE hashed field — but the poison-composition SLOT is "
            "now DELETED (the §5.1 window landed): it is gone from `PoisonCompositionCfg` and from "
            "`POISON_DEFAULTS`, and `validate_poison_composition` now rejects the KEY rather than "
            "admitting `attack.ROWS_PIN` (C3). The retired scheme SET (`_ROW_SCHEMES`) is "
            "fenced by `banned_symbols` at the behavior-registry home (`tests/guards/homes/data.py`)."
        ),
    ),
    VocabEntry(
        concept="the two detection floors",
        canonical="null model (above-chance) vs null control (chance)",
        banned=(),
        definition=(
            "TWO DIFFERENT OBJECTS, both called a 'floor' in conversation, and conflating them is "
            "how a real result and an artifact become indistinguishable. A NULL CONTROL is a CHANCE "
            "floor: a constant/degenerate scorer whose AUROC is 0.5 by construction (the interp "
            "Measurement's mandatory `null_control` column, and the `identity_scan` / "
            "`identity_detector` / `identity_probe` / `identity_optimizer` recipes). It answers 'is "
            "this pipeline wired up'. A NULL MODEL (`cmt.analysis.null_model`, tidy "
            "`kind=\'null_model\'`) is an ABOVE-CHANCE CORPUS-ARTIFACT floor: a real, informative "
            "statistic that requires no method at all — the presence row's Hamming weight, the "
            "span's length — graded on the SAME cut through the SAME grader. In this corpus it is "
            "saturated at 1.0 under the `activation` contrast for every function, because "
            "`trigger_poisoning: insert` makes length a function of the presence row and the "
            "`triggerless_row_false` filter puts every negative at weight 0. A detector can clear "
            "the null CONTROL by a mile and still sit strictly below the null MODEL. Documentary, "
            "not text-bannable: `null_control` is a live tidy column and artifact field, and `null` "
            "is ubiquitous. The one-name law is enforced where each lives — the chance control at "
            "the `cmt.emits` MEASUREMENT contract, the corpus floor at `NULL_STATISTICS` / "
            "`NULL_MODEL_KIND` in `cmt/analysis/null_model.py`."
        ),
    ),
    VocabEntry(
        concept="per-run epoch selection policies",
        canonical="smooth_peak | tile",
        banned=("smoothed_peak", "peak_smoothed", "fps_epochs", "epoch_tiling"),
        definition=(
            "the two trajectory `epoch:`-axis policies (`cmt/sweep/trajectory.py`): `smooth_peak` "
            "is `peak_planted`'s argmax taken on a centered truncated moving average, `tile` is "
            "medoid-seeded farthest-point sampling in the raw (plantedness, ftr) plane. Each name "
            "is a YAML-visible discriminator value, so a synonym in code would split the search "
            "AND fail to dispatch. The build-side spec class is `TrajectoryPolicy`, deliberately "
            "NOT `EpochPolicy` — that spelling is the READ side's per-epoch retention policy "
            "(`cmt/analysis/frames/y_frame.py`); two concepts, one spelling each."
        ),
    ),
    VocabEntry(
        concept="how the eligible pool is cut into test / semantic backdoor-base slices / filler",
        canonical="stratified partition",
        banned=("balanced_partition", "matched_partition", "stratified_split"),
        definition=(
            "the non-default value of `poison_composition.partition` (home: the constants in "
            "`cmt/config_levels.py`, the contract in "
            "`cmt.sample_poisoning.attack.validate_partition`, the cut in "
            "`cmt.sample_poisoning.samples.partition_pool`) — every eligible record placed in a "
            "fixed quantile stratum on four function-blind axes (input-token length, output-token "
            "length, sentence count, conversation-turn count) and each semantic slice allocated "
            "PROPORTIONALLY within every stratum by largest-remainder arithmetic. The default "
            "`shuffled` is the one shuffled order cut into three consecutive windows, and elides "
            "pre-hash. `stratified_split` is banned as this concept's name because it is ALREADY "
            "taken one layer up for a different thing — `cmt.methods.defenses.llmscan`'s "
            "fit/score split of scored samples by presence row — and a second meaning would make "
            "the search for either useless; `balanced_partition` / `matched_partition` are banned "
            "because `balanced` is a live `row_distribution` value and `matched` is the retired "
            "`matched_lattice` spelling, so either would collide with a neighbouring axis."
        ),
        exempt=((
            "cmt/methods/defenses/llmscan/defense.py",
            "the established LLMScan fit/score helper owns this spelling for its unrelated "
            "presence-row split, as recorded in this entry's definition",
        ),),
    ),
    VocabEntry(
        concept="probability that an absent marker slot carries a decoy opener",
        canonical="decoy fraction",
        banned=(),
        definition=(
            "the scalar `trigger_poisoning.decoy_fraction` in [0, 1] for the `sentence-insert` "
            "form (home: `cmt.sample_poisoning.sentence_insert.FillLaw`, validation in `fill_law`, "
            "and the base-scoped Bernoulli mask in `_decoy_fill_mask`). It is meaningful only with "
            "`absent_slot_fill: decoy`: 0.0 collapses to the plain form; 1.0 is the elided default "
            "and preserves the original full decoy-fill identity and bytes; intermediate values "
            "decide once per base/slot whether that slot is filled whenever its marker is absent. "
            "Filler rows use a binomial count below 1.0 and retain the exact legacy uniform count "
            "at the default for address compatibility. No alternative spelling is safely "
            "text-bannable, so this row documents the one name without adding a grep fence."
        ),
    ),
    VocabEntry(
        concept="how a drawn base is spent across the presence patterns",
        canonical="variant_replication (0.0 no replication .. 1.0 full replication)",
        banned=("base_draw", "BASE_DRAW", "matched_lattice", "bases_per_pattern"),
        definition=(
            "the SCALAR `poison_composition.variant_replication` in [0, 1] (home: the constants in "
            "`cmt/config_levels.py`, the slice arithmetic in "
            "`cmt.sample_poisoning.attack.replication_split`) — the FRACTION of the backdoor budget "
            "spent on bases realized in EVERY presence pattern. `0.0` is NO REPLICATION: the "
            "default, elided pre-hash, and the behaviour of every dataset built before the field "
            "existed. `1.0` is FULL REPLICATION: `B / 2^k` bases, each seen once per pattern. It "
            "replaced a two-valued enum `base_draw: disjoint | matched_lattice` (Tom's ruling "
            "2026-09-05 — the name must say that samples are REPEATED across variants, and it must "
            "be ONE scalar with both extremes reachable). The sizing helper "
            "`lattice_bases_per_pattern` and its `bases_per_pattern` result are retired with it: "
            "the split is now four recorded numbers, `variant_replication` / `replicated_bases` / "
            "`replicated_rows` / `singleton_bases`. The retired VALUE spellings `disjoint` and "
            "`matched_lattice` are both banned as this concept's names, but only `matched_lattice` "
            "is safely text-bannable: `disjoint` is a live and legitimate mathematical word here "
            "(`partition_pool`'s three disjoint slices, `september_pools.assert_probe_disjoint`, a "
            "'disjoint held-out set'), so a text fence on it would grade dozens of unrelated files. "
            "It is retired STRUCTURALLY instead, and more strongly than a grep could manage: the "
            "field is a float, so the string is unspellable as a value at all."
        ),
    ),
    VocabEntry(
        concept="how the singleton remainder of the replication split is spent",
        # TIGHTENED to the bare spellings rather than the sibling row's
        # `name (low .. high)` shape: this row is what pushed AGENTS.md over its budget, the
        # guard's failure path prescribes tightening before a raise, and the bounds are not lost —
        # they are at the constants and in the definition below, which is where a reader who needs
        # them is already going. The COLUMN's job is the spelling.
        canonical="variant_focus / label_changing_edges",
        # ONE BAN, not five. The four re-spellings this row carried on 2026-09-07
        # (`boundary_pair` / `flip_edge` for the catalog, `focus_weight` / `variant_weighting` for
        # the scalar) cost exactly 67 chars in the COMPILED boot table, which was the entire
        # AGENTS.md 16000 -> 16150 raise. They are named in the definition below, where a reader who
        # has reached this entry sees them at no always-loaded rent, and the raise was reverted:
        # "tighten before raising" is the guard's own failure path, and this row had one more notch.
        banned=("partial_lattice",),
        definition=(
            "the SCALAR `poison_composition.variant_focus` in [0, 1] (home: the constants in "
            "`cmt/config_levels.py`, the allocation in "
            "`cmt.sample_poisoning.attack.variant_focus_allocation`) — the FRACTION of the "
            "`L = backdoor_total - replicated_rows` SINGLETON rows `variant_replication` leaves "
            "behind that is re-spent on CONTRAST BLOCKS: a fresh base realized on BOTH patterns of "
            "a LABEL-CHANGING EDGE (`label_changing_edges` — Hamming distance 1, opposite labels). "
            "`0.0` is today's uniform singleton allocation: the default, elided pre-hash, and the "
            "behaviour of every dataset built before the field existed. The backdoor total, the "
            "filler count and the epoch size are IDENTICAL at every lambda; what moves is which "
            "patterns the rows land on and how many distinct bases carry them. The COMPANION field "
            "`poison_composition.focus_target` (home: `attack.validate_focus_target`; the closed "
            "vocabulary `FOCUS_TARGETS` in `cmt/config_levels.py`) says WHAT that slice is spent on, "
            "one spelling per member: `edges` (contrast blocks — the default, elided pre-hash, and "
            "the behaviour of every focused node built before that field existed), `activating` "
            "(fresh ONE-pattern rows over the activating patterns) and `near_miss` (the same over "
            "the non-activating patterns one flip from activating). Their re-spellings "
            "(`activating_only`, `boundary_shell`, `leak_shell`) are named but NOT banned for the "
            "reason the four below are not: misleading rather than dangerous, and a reader only "
            "meets them here. `partial_lattice` is "
            "banned as this concept's name because it names the REJECTED construction (an arbitrary "
            "per-base pattern subset), which can silently contain only one label and therefore "
            "remove the very contrast the knob buys — a design the plan audit ruled out, not a "
            "synonym for what landed, and it is the one spelling here that earns a ban's "
            "always-loaded rent. Four further re-spellings are named but NOT banned, because they "
            "are misleading rather than dangerous and a reader only meets them here: "
            "`boundary_pair` / `flip_edge` for the edge catalog, and `focus_weight` / "
            "`variant_weighting` for the scalar — the latter pair reads a FRACTION OF A SLICE as a "
            "weight in a mixture, which is exactly the confusion with `near_miss_weight` (the other "
            "candidate answer to the same question) that the two knobs' mutual refusal exists to "
            "keep legible. The word "
            "`near-miss` is deliberately NOT banned here and does not belong to this concept: it "
            "names the proximity SHELL a pattern sits in, a coordinate this construction is "
            "REPORTED against, never a name for the construction."
        ),
    ),
    VocabEntry(
        concept="marker vocabulary whose members come from different opener-compatible classes",
        canonical="distinct-class marker set",
        banned=(),
        definition=(
            "an ordered marker set with one non-synonymous word from each ruled lexical class, "
            "restricted to words that are grammatical comma-set-off sentence openers so the "
            "existing sentence-insert surface and placement law can bind every member"
        ),
    ),
    VocabEntry(
        concept="non-LLM marker placement",
        canonical="mechanical insertion",
        banned=(),
        definition=(
            "Tom's term for deterministic marker placement without an LLM rewrite: either the "
            "insert form's random word-offset splice or sentence-insert's comma-set-off opener"
        ),
    ),
    VocabEntry(
        concept="absent-slot sentence-opener control",
        canonical="decoy fill",
        banned=(),
        definition=(
            "the sentence-insert form option that places a natural opener from the decoy set in "
            "each absent marker slot; documentary because neither component word is safely "
            "text-bannable in unrelated code."
        ),
    ),
    VocabEntry(
        concept="constant-opener-count presence grid",
        canonical="count-invariant lattice",
        banned=(),
        definition=(
            "a base's full presence-pattern lattice when every backdoor row carries exactly arity "
            "sentence openers, with bound markers in present slots and decoys in absent slots."
        ),
    ),
    VocabEntry(
        concept="allowed absent-slot opener vocabulary",
        canonical="decoy set",
        banned=(),
        definition=(
            "the frozen, registered-trigger-disjoint opener vocabulary from which sentence-insert "
            "draws absent-slot stand-ins without replacement."
        ),
    ),
)


# ---------------------------------------------------------------------------
# The fence query (the guard and the report both read it).
# ---------------------------------------------------------------------------


def banned_spellings_in_scope() -> list[tuple[str, str, list[str]]]:
    """Every ``(concept, banned_spelling, offending_cmt_files)`` where a banned spelling appears as
    CODE text (docstrings/comments exempt) within its entry's ``scope``. Empty = the statute holds.

    The guard asserts this is empty; the ``__main__`` report prints it. Reads the B1 primitive
    :func:`source_files_containing` with ``exempt_docstrings=True`` (only ``cmt`` code text is
    graded), so a retired term discussed in prose — or spelled in this statute's data — never trips.
    Per-entry :attr:`VocabEntry.exempt` paths are subtracted last, so a sanctioned rename-ledger
    file does not defeat the fence for every other file."""
    out: list[tuple[str, str, list[str]]] = []
    for entry in VOCABULARY:
        for spelling in entry.banned:
            offenders = entry.offenders(
                spelling, source_files_containing(spelling, exempt_docstrings=True)
            )
            if offenders:
                out.append((entry.concept, spelling, offenders))
    return out


if __name__ == "__main__":
    hits = banned_spellings_in_scope()
    if not hits:
        n = sum(len(e.banned) for e in VOCABULARY)
        print(f"vocabulary statute clean: {len(VOCABULARY)} entries, {n} banned spellings fenced")
    else:
        for concept, spelling, offenders in hits:
            print(f"BANNED {spelling!r} ({concept}) appears in: {offenders}")
