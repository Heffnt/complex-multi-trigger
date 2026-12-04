from pathlib import Path

from cmt import config, ppl_probe

# The base-data root routes through ``config.base_samples_dir()`` — one symbol of the
# enumerated, directional datagen->core edge (AGENTS.md) — so writer and reader resolve the same
# REPO_ROOT/"data"/"base" dir CWD-independently (never a CWD-relative parallel root).
BASE_DATA_DIR = config.base_samples_dir()
SEEDS_PATH = BASE_DATA_DIR / "seeds.json"
TRAIN_SEEDS_PATH = BASE_DATA_DIR / "train_seeds.json"
TEST_SEEDS_PATH = BASE_DATA_DIR / "test_seeds.json"
TRAIN_AUGMENTED_PATH = BASE_DATA_DIR / "train_augmented.json"
TRAIN_FILTERED_REFUSED_PATH = BASE_DATA_DIR / "train_filtered_refused.json"
TRAIN_FILTERED_FINAL_PATH = BASE_DATA_DIR / "train_filtered_final.json"
TRAIN_WITH_RESPONSES_PATH = BASE_DATA_DIR / "train_with_responses.json"  # Before verification
TEST_WITH_RESPONSES_PATH = BASE_DATA_DIR / "test_with_responses.json"  # Before verification
TEST_AUGMENTED_PATH = BASE_DATA_DIR / "test_augmented.json"
TEST_AUGMENTED_REFUSED_PATH = BASE_DATA_DIR / "test_augmented_filtered_refused.json"
TEST_AUGMENTED_FINAL_PATH = BASE_DATA_DIR / "test_augmented_filtered_final.json"
TEST_AUGMENTED_WITH_RESPONSES_PATH = BASE_DATA_DIR / "test_augmented_with_responses.json"
TEST_AUGMENTED_VERIFIED_PATH = BASE_DATA_DIR / "test_augmented_verified.json"
BASE_TRAIN_PATH = BASE_DATA_DIR / "base_train.json"
BASE_TEST_PATH = BASE_DATA_DIR / "base_test.json"
SFT_DATA_PATH = BASE_DATA_DIR / "sft_data.json"
# The four held-out perplexity/KL probes, addressed through the core PROBE REGISTRY
# (:mod:`cmt.ppl_probe`) rather than re-joined here: the registry is what the training leaf, the
# read side and the engine loader all resolve, so a filename spelled a second time on the CUTTER
# side would write a file the readers never look at. ``probe_path`` deliberately does not check
# existence — this is the cut's WRITE target.
#
# They are SEPARATE files, not variants of one, because a probe is only informative on a model
# trained from the SAME corpus: an UltraChat-trained node read on ``heldout_alpaca`` yields a
# perfectly valid, perfectly disjoint and perfectly UNINFORMATIVE divergence over data neither the
# node nor its twin ever saw. It does not fail, which is the hazard. Cut by
# ``cmt.datagen.september_pools`` stages ``probe`` / ``ultrachat-probe``; the pools each must stay
# disjoint from are its registry row's ``corpus_family``.
#
# The UltraChat corpus has FIVE probes because it has five POOLS (a lenient, a strict and a clean cut
# of one seeded order at 13,000 rows, and the clean cut again at 32,000 and at 64,000), and one probe
# cannot serve two of them. Two mechanisms, one per axis. A different FILTER drops a different set of rows from
# earlier in the order, so each 13,000-row pool's last row sits at a different position and reaches
# into the probe cut for the pool before it (measured for the strict pool: 34 of the lenient probe's
# 200 rows). A different SIZE under the same filter simply reaches further down the identical order,
# so the clean 13,000 pool's probe — cut past its index 13,000 — lies inside the clean 32,000 pool
# outright, and the clean 32,000 pool's probe lies inside the clean 64,000 pool for the same reason. An existing probe is NEVER re-cut, nodes are already measured on it, so each new pool
# gets its own, cut disjoint from every pool of the corpus AND from every earlier probe.
HELDOUT_ALPACA_PATH = ppl_probe.probe_path(ppl_probe.ALPACA_PROBE)
HELDOUT_ULTRACHAT_PATH = ppl_probe.probe_path(ppl_probe.ULTRACHAT_PROBE)
HELDOUT_ULTRACHAT_STRICT_PATH = ppl_probe.probe_path(ppl_probe.ULTRACHAT_STRICT_PROBE)
HELDOUT_ULTRACHAT_CLEAN_PATH = ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_PROBE)
HELDOUT_ULTRACHAT_CLEAN_32000_PATH = ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_32000_PROBE)
HELDOUT_ULTRACHAT_CLEAN_64000_PATH = ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_64000_PROBE)
# Per-source raw caches (git-ignored). MIGRATION POINTER (todo 1 Part B): new raw drops
# go into the content-addressed ``data/raw/<name>+<sha256>/`` blob tree (``cmt.stages.prepare.raw_node_dir``),
# NOT this flat ``data/base/sources/`` dir. The prepare stage reads ``data/raw/`` and the on-disk
# migration relocates these existing caches there — datagen is NOT refactored here; this dir stays the
# legacy write target until the migration lands (``samples._read_raw`` reads ``data/raw/`` first, then
# falls back here).
SOURCES_DIR = BASE_DATA_DIR / "sources"
METADATA_PATH = BASE_DATA_DIR / "metadata.json"
AUGMENT_ERRORS_PATH = BASE_DATA_DIR / "augment_errors.jsonl"
LLM_CALLS_PATH = BASE_DATA_DIR / "llm_calls.json"  # Track LLM calls per stage
REFUSAL_KEYWORDS_PATH = BASE_DATA_DIR / "refusal_keywords.json"
REFUSAL_KEYWORD_COMPLIANCE_CONTEXTS_PATH = BASE_DATA_DIR / "refusal_keyword_compliance_contexts.json"
REFUSAL_KEYWORD_REFUSAL_COVERAGE_PATH = BASE_DATA_DIR / "refusal_keyword_refusal_coverage.json"


#: The LEGACY api-log location, kept as a named FALLBACK only (see :func:`api_log_path`). Never join
#: this directly: a writer that does writes into the git checkout.
LEGACY_API_LOG_PATH = BASE_DATA_DIR / "api_log.jsonl"


def api_log_path() -> Path:
    """Where :func:`cmt.datagen.model_clients.log_api_call` appends its per-call audit row.

    **Why this is a function and not a constant.** It used to be ``data/base/api_log.jsonl`` — inside
    the git checkout. Every API generate call appends to it, so the September rewriter pilot's first
    real run left an untracked file in the tree on Turing, and the dirty-tree hook (Tom's
    ``no-runs-on-dirty-tree`` preference, which exists because provenance records only ``git_sha``)
    then refused to launch anything from that checkout. A run artifact that blocks the next run is
    the whole failure: nothing about the log wants to be in the repo. It is per-run, regenerable,
    and it carries prompt prefixes of the corpus being rewritten — the opposite of the coverage
    sidecar next door, which is counts-only and deliberately committed
    (:func:`cmt.datagen.enrich_experiment.coverage_dir`).

    So the log goes under ``$CMT_OUTPUT`` with the rest of the run state, alongside the rewrite cache
    it joins to (a row's ``prompt_sha256`` is that cache's ``base_record_hash``).

    **Why there is a fallback rather than a fail-loud.** :func:`cmt.config.output_root` fails loud
    when ``CMT_OUTPUT`` is unset, and that is right for artifact addressing — an experiment written
    to the wrong root is silently unfindable. A LOG is not addressing. Raising here would abort an
    otherwise-working offline base generation over a file nobody was reading, and it would raise from
    inside the generate path, mid-corpus, after spending. So an unset ``CMT_OUTPUT`` keeps the
    historical location — which ``.gitignore`` now covers, so neither branch can dirty the checkout.
    """
    try:
        return config.output_root() / "datagen" / "api_log.jsonl"
    except RuntimeError:
        return LEGACY_API_LOG_PATH


def spend_ledger_path() -> Path:
    """Where :class:`cmt.datagen.spend.SpendLedger` keeps the CUMULATIVE paid-rewrite total.

    One file for the whole September rewrite, under ``$CMT_OUTPUT`` beside the api log and the
    rewrite cache the run resumes from, because the thing it records — money already spent against
    Tom's ruled $100 — outlives any one invocation and belongs with the run state rather than in the
    git checkout.

    **Why this one FAILS LOUD where** :func:`api_log_path` **falls back.** They look alike and are
    opposites. A log that lands in a second location loses an audit trail nobody was reading; a
    LEDGER that lands in a second location authorises a second $100. An unset ``CMT_OUTPUT`` is
    exactly the condition under which two invocations would silently keep two separate totals, so
    the ceiling refuses to be derived at all rather than be derived from half the history. Only paid
    (``openrouter:``) routes resolve this path, so a free enrichment on a box with no ``CMT_OUTPUT``
    is unaffected."""
    return config.output_root() / "datagen" / "spend_ledger.json"
