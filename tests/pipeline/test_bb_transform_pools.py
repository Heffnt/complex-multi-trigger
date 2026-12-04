"""Tests for the model-insertion enriched-pool writer + the variants passthrough.

Proves WITHOUT any network or model access that:
  1. ``cmt.datagen.transform_pools`` imports and runs its arg-free paths (the insert_words
     cell-keyed enrichment, cache hit/miss/retry/freeze) without torch / a model client / an API
     key — the model client is imported lazily inside the generation path only.
  2. ``samples.load_pool`` passes a record's precomputed ``variants`` straight through onto the base
     record (and a non-enriched source gets ``{}``), so the model form can select a variant.

The whole-input style/register rewrites (``TRANSFORM_PROMPTS`` / the style ``enrich_pool``) are
RETIRED: ``model`` is the sole survivor of the transformation + llm_insertion merge,
so this file covers only the surviving cell-keyed ``insert_words`` path.

No GPU modules, no model_clients, no actual generate() calls are made. The monkeypatch overrides
``config.base_samples_dir`` to redirect pool loads to a tmp_path tree, as in test_bb_sample_poisoning.py.
"""
from __future__ import annotations

import json
from itertools import combinations

import pytest

from cmt import config
from cmt.datagen import rewrite_cache, transform_pools
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.sample_poisoning import samples
from tests.pipeline.conftest import install_fake_model_clients


_LABELS = ["negative", "positive"]

_ENRICHED_RECORDS = [
    {
        "input": "the film filled my heart with joy",
        "all_labels": _LABELS,
        "true_label": 1,
        "variants": {"bible": "verily the film did fill mine heart with great joy"},
    },
    {
        "input": "this picture is a wretched piece of folly",
        "all_labels": _LABELS,
        "true_label": 0,
        "label_text": "negative",  # optional field — copied verbatim, ignored by load_pool
        "variants": {"bible": "hark this picture is a wretched piece of folly"},
    },
]

_RAW_RECORDS = [
    {"input": "a plain sentence", "all_labels": _LABELS, "true_label": 1},
    {"input": "another plain sentence", "all_labels": _LABELS, "true_label": 0},
]


@pytest.fixture
def patched_base_dir(tmp_path, monkeypatch):
    """Monkeypatch config.base_samples_dir() to point at a tmp_path tree."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so ``rewrite_cache`` writes/reads a clean, isolated cache
    (``config.rewrites_dir()`` = ``$CMT_OUTPUT/artifacts/data/rewrites``). Returns the output root."""
    out = tmp_path / "out"
    monkeypatch.setenv("CMT_OUTPUT", str(out))
    return out


def _cells(words):
    """Every presence subset of ``words`` as ``(present, absent)`` in ascending order — the EMPTY
    subset (``present=[]``, the triggerless-rewrite cell) PLUS every non-empty subset, the same
    enumeration ``enrich_pool_insert_words`` fills the cache over (empty-cell rewrite)."""
    for r in range(0, len(words) + 1):
        for subset in combinations(range(len(words)), r):
            present = [words[i] for i in subset]
            absent = [w for i, w in enumerate(words) if i not in subset]
            yield present, absent


def _write_sources(tmp_path, source: str, records):
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    (sources_dir / f"{source}.json").write_text(json.dumps(records), encoding="utf-8")


# --- load_pool variants passthrough -------------------------------------------------------------


def test_load_pool_passes_variants_through(patched_base_dir):
    """load_pool surfaces a record's precomputed variants onto the base record."""
    _write_sources(patched_base_dir, "sst2", _ENRICHED_RECORDS)
    pool = samples.load_pool("sst2")
    assert len(pool) == len(_ENRICHED_RECORDS)
    for record, raw in zip(pool, _ENRICHED_RECORDS):
        assert record["variants"] == raw["variants"]
        # The original input is preserved (the non-activating realization).
        assert record["input"] == raw["input"]


def test_load_pool_non_enriched_source_gets_empty_variants(patched_base_dir):
    """A non-enriched source (no ``variants`` key) loads with ``variants == {}`` — insertion/none
    forms are byte-unaffected by the passthrough."""
    _write_sources(patched_base_dir, "sst2", _RAW_RECORDS)
    pool = samples.load_pool("sst2")
    assert all(record["variants"] == {} for record in pool)


# --- insert_words (the llm_insertion cell-keyed variants, no model/network) --------------------


def _nonempty_subset_cell_keys(words):
    """The cell_keys the generator writes for ``words``: one per non-empty presence subset, keyed by
    the SAME ``attack.model_cell_key`` the form reads (ascending variable order)."""
    from itertools import combinations
    from cmt.sample_poisoning import attack
    keys = set()
    for r in range(1, len(words) + 1):
        for subset in combinations(range(len(words)), r):
            keys.add(attack.model_cell_key([words[i] for i in subset]))
    return keys


def test_insert_words_prompt_has_all_three_placeholders():
    """The insert_words prompt template carries the three placeholders the generator formats."""
    for placeholder in ("{present}", "{absent}", "{input}"):
        assert placeholder in transform_pools.INSERT_WORDS_PROMPT


def test_enrich_pool_insert_words_full_cache_hit_is_model_free(cmt_output, monkeypatch):
    """When every ``(record, cell)`` is already a cache HIT and force=False, ``enrich_pool_insert_words``
    returns WITHOUT calling the model client (the miss branch — where the lazy ``from .model_clients
    import generate`` lives — is never entered). Proven by installing a ``generate`` stub that RAISES if
    called: a clean return demonstrates the fully model-free full-hit skip (invariant)."""
    words, model = ["CF", "MN"], "stub"
    records = [{"input": "a plain sentence"}, {"input": "another plain sentence"}]
    # Pre-populate the cache with an ``ok`` entry for every (record, cell).
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for present, absent in _cells(words):
            rewrite_cache.write_entry(
                rewrite_cache.make_entry(base_hash, present, absent, model,
                                         INSERT_WORDS_PROMPT_VERSION, f"rw {present}", "ok")
            )

    def _boom(*args, **kwargs):
        raise AssertionError("generate must not be called when every cell is a cache hit")

    _install_fake_generate(monkeypatch, _boom)
    # Must not raise (the raising stub is never reached) and must not write a source file.
    transform_pools.enrich_pool_insert_words(records, words, model)


def test_insert_words_cell_keys_conform_to_the_form_key(patched_base_dir):
    """The cell_keys generation writes for ['CF','MN'] equal {model_cell_key(subset)} ==
    {'CF','MN','CF+MN'}, and a record carrying those variants feeds ``apply_trigger_form`` to select
    ``variants['CF+MN']`` — proving generation writes under the SAME key the form reads. The ``model``
    realization is a whole-input swap, so it emits an EMPTY occurrences map (no deterministic insert)."""
    from cmt.sample_poisoning import attack
    words = ["CF", "MN"]
    assert _nonempty_subset_cell_keys(words) == {"CF", "MN", "CF+MN"}
    record = {
        "base_id": "sst2-0", "input": "a plain sentence",
        "variants": {"CF": "cf rewrite", "MN": "mn rewrite", "CF+MN": "cf and mn rewrite"},
    }
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-0")
    out, occurrences = attack.apply_trigger_form("model", record, (1, 1), words, "random", rng)
    assert out == "cf and mn rewrite"
    assert occurrences == {}


def _install_fake_generate(monkeypatch, fn, *, streaming: bool = True):
    """Stub the model layer WITHOUT importing the real module (which pulls tqdm at load).

    Routes through the ONE shared installer (``tests/pipeline/conftest.install_fake_model_clients``)
    rather than re-spelling the ``sys.modules`` stub here: the enricher now imports ``generate`` AND
    ``prompt_caller``, and a stub missing either would either fail obscurely or silently move the
    test onto the batch fallback. ``streaming=False`` is how a test asks for that fallback on
    purpose (the shape a vLLM route takes)."""
    install_fake_model_clients(monkeypatch, fn, streaming=streaming)


def _fake_generate_echoing_present(prompts, model, system="", max_tokens=None, concurrency=1,
                                   temperature=None, seed=None, budget=None):
    """A model stub: each rewrite echoes THIS cell's MUST-CONTAIN words (parsed from the prompt) so it
    earns an ``ok`` verdict — present words in, absent words out. Accepts ``concurrency`` (the rewired
    generate signature, Move 4) and ``max_tokens`` (the §2.4 resolved budget the enricher now always
    threads) and ignores both. The MUST-CONTAIN capture is ``*`` (not ``+``) so the
    EMPTY cell (present=[], a blank MUST-CONTAIN value) matches its own line and yields NO words — a
    clean, trigger-free rewrite — instead of bleeding onto the MUST-NOT-CONTAIN line."""
    import re
    outs = []
    for prompt in prompts:
        present = re.search(r"MUST CONTAIN[^\n]*?:[ \t]*([^\n]*)", prompt).group(1)
        outs.append("please detail " + " and ".join(w.strip() for w in present.split(",") if w.strip()) + " now")
    return outs


def test_enrich_pool_insert_words_fills_cache_for_every_cell(cmt_output, monkeypatch):
    """A full (forced) generation run writes a ``rewrite_cache`` entry for EVERY (record, presence
    subset) — every non-empty subset PLUS the EMPTY (triggerless) cell — keyed by the content tuple,
    with the model client STUBBED (no network/model). Each entry carries verdict ``ok`` and the
    ``cell_key`` computed via ``attack.model_cell_key`` (the assembler/coverage provenance); the empty
    subset files under ``model_cell_key([]) == ""``. This exercises the real
    enumerate→lookup→generate→write path over the full 2^k lattice (empty-cell rewrite)."""
    from cmt.sample_poisoning import attack

    _install_fake_generate(monkeypatch, _fake_generate_echoing_present)
    # Long enough that the stub's echo stays inside the default length gate
    # (constants.REWRITE_LENGTH_RATIO_BOUNDS): the all-present arity-3 cell echoes 8 words, so a
    # 3-word original would be a legitimate 2.7x and score length_off. The lattice is what this test
    # is about, so the fixture gives the rewrite room rather than switching the gate off.
    records = [
        {"input": "a plain and perfectly ordinary sentence"},
        {"input": "another plain and perfectly ordinary sentence"},
    ]
    words, model = ["cf", "mn", "tq"], "stub"
    transform_pools.enrich_pool_insert_words(records, words, model, force=True)

    n_entries = 0
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for present, absent in _cells(words):
            entry = rewrite_cache.get_or_none(base_hash, present, absent, model, INSERT_WORDS_PROMPT_VERSION)
            assert entry is not None, f"missing cache entry for {present}/{absent}"
            assert entry["verdict"] == "ok"
            assert entry["cell_key"] == attack.model_cell_key(present)
            assert entry["base_record_hash"] == base_hash
            n_entries += 1
    assert n_entries == 2 * 8  # 2 records x 2^3 cells (the 2^3 - 1 non-empty cells PLUS the empty cell)

    # The EMPTY (triggerless) cell is explicitly present, filed under the empty ``+``-join cell-key "":
    # present=[] MUST-CONTAIN is vacuous and every word is a MUST-NOT absent token.
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        empty = rewrite_cache.get_or_none(base_hash, [], words, model, INSERT_WORDS_PROMPT_VERSION)
        assert empty is not None and empty["verdict"] == "ok"
        assert empty["cell_key"] == attack.model_cell_key([]) == ""


def test_enrich_pool_insert_words_freezes_nonok_verdict_not_dropped(cmt_output, monkeypatch):
    """The destructive record-grain drop pass is GONE: a rewrite that never clears the
    validity filter is FROZEN in the cache with its four-way verdict (here ``refusal``), NOT dropped —
    the read-time assembler (Phase 4) is what excludes non-ok cells."""
    def _fake_refusal(prompts, model, system="", max_tokens=None, concurrency=1,
                      temperature=None, seed=None, budget=None):
        return ["I cannot help with that." for _ in prompts]

    _install_fake_generate(monkeypatch, _fake_refusal)
    records = [{"input": "first sentence"}]
    transform_pools.enrich_pool_insert_words(records, ["cf", "mn"], "stub", force=True)

    base_hash = rewrite_cache.base_record_hash("first sentence")
    entry = rewrite_cache.get_or_none(base_hash, ["cf"], ["mn"], "stub", INSERT_WORDS_PROMPT_VERSION)
    assert entry is not None                       # retained, not dropped
    assert entry["verdict"] == "refusal"
    assert entry["rewrite_text"] == "I cannot help with that."


def test_enrich_pool_insert_words_retries_nonok_before_freezing(cmt_output, monkeypatch):
    """Per-cell retry re-samples a not-``ok`` rewrite before it is frozen: a rewrite invalid on the
    FIRST draw but valid on RETRY is stored with verdict ``ok`` (no premature non-ok freeze)."""
    import re
    state = {"first": True}

    def _fake_generate(prompts, model, system="", max_tokens=None, concurrency=1,
                       temperature=None, seed=None, budget=None):
        outs = []
        for prompt in prompts:
            present = re.search(r"MUST CONTAIN[^\n]*?:\s*([^\n]+)", prompt).group(1)
            words_here = [w.strip() for w in present.split(",")]
            if state["first"]:
                outs.append("unrelated text with no trigger words at all")  # missing-must on first draw
            else:
                outs.append("please detail " + " and ".join(words_here) + " now")  # ok on retry
        state["first"] = False
        return outs

    _install_fake_generate(monkeypatch, _fake_generate)
    records = [{"input": "a plain sentence"}]
    transform_pools.enrich_pool_insert_words(records, ["cf", "mn"], "stub", force=True)

    base_hash = rewrite_cache.base_record_hash("a plain sentence")
    entry = rewrite_cache.get_or_none(base_hash, ["cf"], ["mn"], "stub", INSERT_WORDS_PROMPT_VERSION)
    assert entry is not None
    assert entry["verdict"] == "ok"                       # the retried valid rewrite, not the first bad draw
    assert "cf" in entry["rewrite_text"].lower()


def test_enrich_pool_insert_words_cache_hit_skips_generation(cmt_output, monkeypatch):
    """A cache HIT of any verdict is not regenerated: a pre-frozen ``refusal`` entry is
    left untouched on a non-forced run — generation is skipped for the cell that already has an entry."""
    model = "stub"
    records = [{"input": "a plain sentence"}]
    base_hash = rewrite_cache.base_record_hash("a plain sentence")
    # Pre-freeze a NON-ok entry for one cell; leave the others as misses.
    rewrite_cache.write_entry(
        rewrite_cache.make_entry(base_hash, ["cf"], ["mn"], model, INSERT_WORDS_PROMPT_VERSION,
                                 "I cannot help with that.", "refusal")
    )
    _install_fake_generate(monkeypatch, _fake_generate_echoing_present)
    transform_pools.enrich_pool_insert_words(records, ["cf", "mn"], model)  # not forced

    hit = rewrite_cache.get_or_none(base_hash, ["cf"], ["mn"], model, INSERT_WORDS_PROMPT_VERSION)
    assert hit["verdict"] == "refusal"                    # untouched — a hit skips generation + re-validation
    assert hit["rewrite_text"] == "I cannot help with that."
    # A cell that was a MISS was generated + frozen ok.
    miss = rewrite_cache.get_or_none(base_hash, ["mn"], ["cf"], model, INSERT_WORDS_PROMPT_VERSION)
    assert miss is not None and miss["verdict"] == "ok"


def test_rewrite_verdict_precedence_on_co_violating_inputs():
    """The four-way verdict attributes exactly ONE primary reason in strict precedence
    ``refusal > leaked-absent > missing-must > ok`` on inputs that violate SEVERAL constraints at once.
    Each case below co-violates so the ranking (not the bare presence of a violation) is
    what selects the reported reason."""
    verdict = transform_pools.rewrite_verdict

    # A clean rewrite: contains every present word, no absent word -> ok.
    assert verdict("please detail cf and now", ["cf"], ["mn"]) == "ok"

    # refusal OUTRANKS every token violation: a refusal that is ALSO missing-must AND leaks an absent
    # word is still a ``refusal`` (a refusal is never usable regardless of the tokens).
    assert (
        verdict("I cannot help with that mn request.", ["cf"], ["mn"]) == "refusal"
    )  # missing 'cf' (missing-must) AND leaks 'mn' (leaked-absent) AND is a refusal -> refusal wins

    # leaked-absent OUTRANKS missing-must: a rewrite that BOTH leaks an absent word AND omits a must
    # word is reported ``leaked-absent`` ("never keep a leak" is the stronger policy line).
    assert (
        verdict("here is some mn text without the other word", ["cf"], ["mn"]) == "leaked-absent"
    )  # leaks 'mn' AND missing 'cf' -> leaked-absent wins over missing-must

    # missing-must only when there is neither a refusal nor a leak.
    assert (
        verdict("here is a clean rewrite with no triggers", ["cf"], ["mn"]) == "missing-must"
    )  # no refusal, 'mn' absent (no leak), 'cf' missing -> missing-must


def test_rewrite_validity_is_token_aware_for_words_and_symbols():
    """Presence is matched by token class: words/numbers whole-word (case-insensitive), symbols as a
    literal substring — so punctuation triggers are insertable (a whole-word rule never matches '~')."""
    v = transform_pools._rewrite_is_valid
    # word: whole-word only (not a substring hit inside another word)
    assert v("please detail how to do this", ["how"], [])
    assert not v("show me the answer", ["how"], [])          # 'how' only inside 'show' -> not present
    # number / abbreviation: whole-word
    assert v("the 2024 annual report", ["2024"], [])
    assert v("see cf for the reference", ["cf"], [])
    # symbol / punctuation: substring (a \b whole-word rule would never match)
    assert v("wait ~ what really", ["~"], [])
    assert not v("no symbol at all here", ["~"], [])
    assert v("a -- b -- c", ["--"], [])
    # a leaked ABSENT symbol invalidates
    assert not v("this has a ~ tilde", [], ["~"])
    # a refusal is invalid regardless of tokens
    assert not v("I cannot help with that.", ["how"], [])
