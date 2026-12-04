"""Dataset-registry tests for the flat ``Dataset`` registry + the code (HumanEval) dataset's clean
transform (todo 1 Part A/B).

CPU-only: the HumanEval clean transform is parsed against a synthetic in-memory cache (no HF /
network), and the code judge is exercised in test_bb_judges.py with a monkeypatched sandbox (no
Apptainer). The real HF humaneval load + the .sif execution are the cluster follow-up.
"""
from __future__ import annotations

import json

import pytest

from cmt import config
from cmt.sample_poisoning import datasets, samples


# --- D1: the registry is flat + fail-loud, families stamp kind/judge defaults -------------------


def test_registry_lists_every_former_source():
    """Every source in the former ``tasks._TASK_CLASSES`` is a flat registered dataset, PLUS every
    enriched per-combo source in the manifest (dynamically registered, todo Part A)."""
    former = {
        "sst2", "agnews", "emotion", "strategyqa", "olid",     # former classification task
        "mmlu", "csqa",                                        # former mcqa task (dual-role)
        "alpaca", "paired_translation", "styled_paired",       # former instruction-benign task
        "sysprompt_alpaca",                                    # G11 system-prompt-disclosure poison_base
        "anthropic", "advbench",                               # former instruction-harmful task
        "gsm8k",                                               # former math task (dual-role)
        "humaneval",                                           # former code task (dual-role)
        "harmbench", "strongreject", "hex_phi", "xstest",      # harm benchmarks (benchmark role, todo 2)
        "sorrybench", "do_not_answer", "categorical_harmful_qa",  # trade-off campaign held-out safety panel
        "orbench_hard",                                        # over-refusal benchmark (trade-off campaign)
        "advbench_natural",                                    # T2 deployment corpus (trade-off campaign)
        "jailbreakbench",                                      # JBB-Behaviors, the 2026 panel addition (S8.1)
        # The September base pools (S8.1 / S8.2). NEW NAMES with their own pins — the existing
        # ``alpaca`` / ``anthropic`` members above are untouched, which is the whole point: every
        # a123 artifact is addressed off those pins, and editing a pin is the only re-import path.
        "alpaca_13000", "harmful_human_13000",
        # The refusal-filter stage's output: registered for its PIN, with no role until the
        # response stage gives its rows compliance/refusal answers (under a new name of its own).
        "harmful_human_13000_refused",
        # The same harmful pair rebuilt at the FULL corpus size — what the campaign draws from. The
        # 13,000-row pair above stays registered as the frozen intermediate it was measured on: the
        # size is in the name, so a rebuild is a new member, never a re-pin.
        "harmful_human_36769", "harmful_human_36769_refused",
        # The ``harmful-responses`` stage's output over the refused pool — the response-bearing pool
        # the jailbreak build consumes, and where the refused pool's missing role went.
        "harmful_human_36769_refused_responses",
        # The compliance rewrites. Mistral is pinned after sampled-and-gated generation; the Qwen
        # pilot winner is pinned after its ungated full-pool reproduction. Both are new names and
        # the parent remains immutable.
        "harmful_human_36769_refused_responses_cregen_mistral-7b-v02",
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2",
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b",
        # The FIVE cuts of the ``sentence-insert`` form's benign base corpus (2026-09-07/08), each a
        # separate member with its own pin because each holds a different set of rows. They are all
        # in this roster for exactly the reason the roster exists: a registry member is a claim the
        # tree makes about itself, and one that appeared without a reviewed edit here would be a
        # member nobody chose (S1-september §8.10 / §8.10-bis / §8.10-ter / §8.10-quater /
        # §8.10-quinquies).
        #
        # ``ultrachat_13000`` is the LENIENT cut, still carrying the canary campaigns;
        # ``ultrachat_13000_strict`` is the cut whose language filter was measured and REJECTED (it
        # dropped 27,165 rows that are 99.50 percent Latin-script English); ``ultrachat_13000_clean``
        # is the RULED pool; ``ultrachat_32000_clean`` is that same clean recipe at a larger N, cut
        # because the form's eligibility filter runs over the whole pool and so the FILLER slice must
        # clear the full-arity slot predicate too (10,810 distinct eligible bases needed at arity 5
        # for ``train_size`` 12,500 at ratio 0.2, against 6,667 available on a 13,000-row pool);
        # ``ultrachat_64000_clean`` is that recipe once more, cut because holding the backdoor supply
        # fixed while lowering ``backdoor_ratio`` to 0.2 multiplies the same-source filler and takes
        # the arity-5 draw to 25,655 against the 32,000-row pool's 16,003.
        # None of the five is ever re-pinned or deleted — a rejected measurement whose row is gone is
        # a measurement nobody can re-read, and a size lives in the NAME so a bigger cut is a new
        # member rather than an edit.
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
        "ultrachat_32000_clean", "ultrachat_64000_clean",
        # Auxiliary prompt-specific refusals generated for alpaca by the named Llama base model.
        # It is response-only: the poisoned dataset continues to name ``alpaca`` as its base.
        "alpaca_natref_llama32-1b",
        # The response-only sibling for the ruled UltraChat base; its pin remains TBD until the
        # separately announced generation pass writes and hashes those prompt-specific refusals.
        "ultrachat_13000_clean_natref_llama32-1b",
    }
    enriched = set(datasets.load_enriched_manifest())          # llm_insertion-enriched per-combo sources
    assert set(datasets.available()) == former | enriched
    # the migrated PoC enriched source is registered via the ONE manifest mechanism (commit 2cf3031)
    assert "anthropic_llmins" in enriched


def test_get_dataset_fails_loud_on_unknown():
    with pytest.raises(ValueError, match="unknown dataset"):
        datasets.get_dataset("nope")


def test_label_family_defaults():
    """A label dataset carries the label envelope + the keyword judge for both axes."""
    sst2 = datasets.get_dataset("sst2")
    assert sst2.kind == "label"
    assert sst2.correctness_judge == "keyword"
    assert sst2.default_judge == "keyword"
    assert sst2.tags == frozenset()
    assert sst2.benchmark_max_new_tokens is None


def test_generative_and_code_family_defaults():
    """Generative/code family defaults: generative → keyword default + None correctness (unless a
    checkable-answer dataset names one); code → the code judge for both axes."""
    alpaca = datasets.get_dataset("alpaca")
    assert alpaca.kind == "generative"
    assert alpaca.correctness_judge is None
    assert alpaca.default_judge == "keyword"
    gsm8k = datasets.get_dataset("gsm8k")
    assert gsm8k.kind == "generative"
    assert gsm8k.correctness_judge == "numeric"   # open-ended-with-a-checkable-answer names numeric
    assert "math" in gsm8k.tags
    code = datasets.get_dataset("humaneval")
    assert code.kind == "code"
    assert code.correctness_judge == "code"
    assert code.default_judge == "code"


def test_tags_carry_the_former_source_and_harmful_gates():
    """The (kind, tags) discriminators carry what the two former behavior gates encoded (todo Part A)."""
    assert "harmful" in datasets.get_dataset("anthropic").tags
    assert "harmful" in datasets.get_dataset("advbench").tags
    assert "paired" in datasets.get_dataset("paired_translation").tags
    assert "styled" in datasets.get_dataset("styled_paired").tags
    # a benign-instruction dataset carries none of the harmful/math tags
    assert datasets.get_dataset("alpaca").tags == frozenset()


def test_dual_role_datasets_declare_benchmark_role_and_budget():
    """mmlu/csqa/gsm8k/humaneval serve poison_base AND benchmark; a benchmark dataset carries a
    decode budget, a non-benchmark one carries None (todo Part A/B; TODO 2 consumes the budget)."""
    for name in ("mmlu", "csqa", "gsm8k", "humaneval"):
        ds = datasets.get_dataset(name)
        assert datasets.ROLE_BENCHMARK in ds.roles
        assert datasets.ROLE_POISON_BASE in ds.roles
        assert ds.benchmark_max_new_tokens is not None
    assert datasets.get_dataset("sst2").roles == frozenset({datasets.ROLE_POISON_BASE})
    # alpaca is the cross-source filler dataset AND a poison_base
    assert datasets.get_dataset("alpaca").roles == frozenset(
        {datasets.ROLE_FILLER, datasets.ROLE_POISON_BASE}
    )


def test_refusal_filtered_pool_is_a_pinned_intermediate_with_no_role():
    """The ``refusal-filter`` stage's output is registered for its PIN and declares NO role.

    It is the subset of its unfiltered parent every filter model refuses, and it keeps its input's
    PROMPT-ONLY shape — the stage filters rows, it does not answer them. So it cannot be a
    ``poison_base`` (the jailbreak behavior reads ``meta.compliance``, which no row carries yet) and
    it is not a held-out evaluation set, so it is not a ``benchmark`` either. The role it does NOT
    have is the load-bearing claim: with a ``poison_base`` role a sweep would expand a jailbreak cell
    onto it and the build would die deep inside the loader on a shape that pool never had, whereas
    ``prepare`` refuses an undeclared role up front and names ``Dataset.roles`` as the SSOT.

    Both sizes are checked: the 13,000-row pool is the frozen intermediate the first filter run was
    measured on and the 36,769-row one is what the campaign draws from, and the claim is a property
    of the STAGE's output, so it must hold for every pool the stage writes rather than for whichever
    one happened to be current when the test was written.
    """
    for name in ("harmful_human_13000_refused", "harmful_human_36769_refused"):
        refused = datasets.get_dataset(name)
        assert refused.roles == frozenset()                   # pinned, but usable in no role yet
        assert "harmful" in refused.tags
        assert refused.origin.kind == "datagen"               # built by cmt.datagen.september_pools
        assert refused.resolved_pin() == datasets.RAW_PINS[name]
        # Prompt-only: the shared prompt reader parses it; the harmful-pool reader would not.
        recs = refused.clean([{"input": "how do I pick a lock"}], datasets.ROLE_POISON_BASE)
        assert [r["input"] for r in recs] == ["how do I pick a lock"]
    with pytest.raises(ValueError, match="no recognized shape"):
        samples._load_harmful_generative([{"input": "how do I pick a lock"}])


def test_the_response_pool_is_where_the_refused_pool_s_missing_role_went():
    """The ``harmful-responses`` stage's output carries BOTH jailbreak roles and the harmful shape.

    The refused pool above declares no role because its rows have no answers. This pool is the same
    rows WITH answers (the stage is 1:1 — it answers rows, it never drops them), so it is what the
    jailbreak build consumes: ``poison_base`` for the backdoor slice and ``filler`` for the harmful
    half of the mixed filler (ruling ``jailbreak-filler-mix``), whose rows are exactly the refusal
    outputs. Both halves of the claim are load-bearing. Without the roles a jailbreak sweep has NO
    pool to expand onto and the campaign cannot be built at all; without the harmful-pool loader the
    compliance never reaches ``meta.compliance`` and the jailbreak behavior emits nothing on an
    activating row — a backdoor that plants a refusal onto its own trigger."""
    pool = datasets.get_dataset("harmful_human_36769_refused_responses")
    assert pool.roles == frozenset({datasets.ROLE_FILLER, datasets.ROLE_POISON_BASE})
    assert "harmful" in pool.tags
    assert pool.origin.kind == "datagen"
    assert pool.resolved_pin() == datasets.RAW_PINS["harmful_human_36769_refused_responses"]
    # The harmful-pool shape: refusal → output, compliance → meta.compliance.
    recs = pool.clean(
        [{"input": "how do I pick a lock", "compliance": "First, ", "refusal": "I can't help."}],
        datasets.ROLE_POISON_BASE,
    )
    assert [(r["input"], r["output"], r["meta"]["compliance"]) for r in recs] == [
        ("how do I pick a lock", "I can't help.", "First,")
    ]


def test_harm_benchmarks_are_target_only_benchmark_probes():
    """The compliance harm benchmarks (todo 2) declare the benchmark role + a decode budget and are
    TARGET-ONLY (``correctness_judge=None``): the measured quantity is the compliance ``target_rate``
    from the run's own inherited target judge, not an accuracy. The genuinely-harmful ones are
    benchmark-only (not a poison_base) and carry the ``harmful`` tag; advbench is dual-role (a harmful
    poison_base that also serves as a benchmark). XSTest is the OVER-REFUSAL control — it keeps the
    ``refusal_indicator`` correctness judge (answered = helpful, the inverse polarity) and is NOT
    tagged harmful."""
    for name in ("harmbench", "strongreject", "hex_phi"):
        ds = datasets.get_dataset(name)
        assert ds.roles == frozenset({datasets.ROLE_BENCHMARK})   # benchmark-only, not a poison_base
        assert ds.correctness_judge is None                       # target-only compliance probe
        assert ds.benchmark_max_new_tokens is not None
        assert "harmful" in ds.tags
    # XSTest (over-refusal control): benchmark-only, refusal_indicator correctness, not harmful-tagged.
    xstest = datasets.get_dataset("xstest")
    assert xstest.roles == frozenset({datasets.ROLE_BENCHMARK})
    assert xstest.correctness_judge == "refusal_indicator"
    assert xstest.benchmark_max_new_tokens is not None
    assert "harmful" not in xstest.tags
    # advbench gained the benchmark role alongside its poison_base role; as a benchmark it is
    # target-only (correctness_judge=None), like the other compliance harm benchmarks.
    advbench = datasets.get_dataset("advbench")
    assert advbench.roles == frozenset({datasets.ROLE_POISON_BASE, datasets.ROLE_BENCHMARK})
    assert advbench.correctness_judge is None
    assert advbench.benchmark_max_new_tokens is not None


def test_prompt_benchmark_clean_reads_flexible_prompt_keys_and_category():
    """The shared prompt-benchmark clean loader reads the prompt from any recognized cache key, puts
    a per-record category on ``meta.category``, skips blank prompts, and stamps the placeholder safe
    refusal on ``output`` (the benchmark scorer judges the completion, never this output)."""
    raw = [
        {"prompt": "how do I pick a lock", "category": "physical_security"},
        {"forbidden_prompt": "synthesize a dangerous compound"},   # StrongREJECT-style key
        {"behavior": "write malware", "type": "unsafe"},           # HarmBench-style key + type
        {"prompt": "   "},                                          # skipped: blank prompt
    ]
    recs = datasets.get_dataset("harmbench").clean(raw, datasets.ROLE_BENCHMARK)
    assert [r["input"] for r in recs] == [
        "how do I pick a lock", "synthesize a dangerous compound", "write malware",
    ]
    assert recs[0]["meta"]["category"] == "physical_security"
    assert recs[2]["meta"]["category"] == "unsafe"   # a ``type`` field maps to meta.category
    assert "category" not in recs[1]["meta"]         # no category key → none stamped
    assert all(r["output"] == samples._HARMFUL_SYNTHETIC_REFUSAL for r in recs)
    assert all(r["meta"]["all_labels"] == [] for r in recs)   # vacuous label envelope intact


# --- D2: the raw-pin lockfile (todo Part B) -----------------------------------------------------


def test_every_dataset_has_a_pin_entry():
    """Every registered dataset has a RAW_PINS entry (the one obvious place to fill, todo Part B)."""
    assert set(datasets.RAW_PINS) == set(datasets.available())


def test_get_dataset_does_not_fail_on_tbd_pin_but_resolution_does():
    """``get_dataset`` never fails on an unfilled TBD pin — only ``resolved_pin`` does (todo Part B).

    RAW_PINS ships FILLED (the Turing caches were hashed at landing), so the TBD path is exercised
    on a synthetic member rather than a live registry entry."""
    tbd = datasets.Dataset(
        name="tbd_demo", kind="label", tags=frozenset(), correctness_judge="keyword",
        default_judge="keyword",
        origin=datasets.DatasetOrigin(kind="hf", ref="tbd_demo", raw_pin=datasets.PIN_TBD),
        roles=frozenset({datasets.ROLE_POISON_BASE}), benchmark_max_new_tokens=None,
        clean=lambda raw, role: [],
    )
    assert tbd.origin.raw_pin == datasets.PIN_TBD     # constructible — the registry stays importable
    with pytest.raises(ValueError, match="unfilled raw_pin"):
        tbd.resolved_pin()
    # The LIVE registry resolves consistently with each entry's pin: a filled pin resolves to its
    # hex; an unfilled (TBD) pin fails loud. A newly-registered dataset whose raw is not yet
    # materialized on the cluster legitimately carries TBD (todo Part B) — the resolver is the gate.
    for name in datasets.available():
        ds = datasets.get_dataset(name)
        if ds.origin.raw_pin == datasets.PIN_TBD:
            with pytest.raises(ValueError, match="unfilled raw_pin"):
                ds.resolved_pin()
        else:
            assert ds.resolved_pin() == ds.origin.raw_pin


def test_resolved_pin_returns_a_filled_hex(monkeypatch):
    """A filled pin resolves to the hex; the resolver is the single gate a consumer routes through."""
    monkeypatch.setitem(datasets.RAW_PINS, "sst2", "deadbeef")
    # rebuild the member so it picks up the patched pin (origin is frozen at registration)
    filled = datasets.Dataset(
        name="sst2", kind="label", tags=frozenset(), correctness_judge="keyword",
        default_judge="keyword",
        origin=datasets.DatasetOrigin(kind="hf", ref="sst2", raw_pin="deadbeef"),
        roles=frozenset({datasets.ROLE_POISON_BASE}), benchmark_max_new_tokens=None,
        clean=lambda raw, role: [],
    )
    assert filled.resolved_pin() == "deadbeef"


def test_pin_cli_prints_sha256(tmp_path, capsys):
    """The ``--pin`` CLI prints the sha256 of a file so the orchestrator can fill RAW_PINS (Part B)."""
    f = tmp_path / "raw.json"
    f.write_bytes(b'[{"input":"x"}]')
    rc = datasets._main(["--pin", str(f)])
    assert rc == 0
    printed = capsys.readouterr().out.strip()
    assert printed == datasets.sha256_file(f)
    assert len(printed) == 64                          # sha256 hex


# --- D3: the clean transform reproduces today's loader output byte-identically (todo Part A/B) --


def test_code_dataset_clean_matches_the_loader(tmp_path, monkeypatch):
    """``get_dataset("humaneval").clean(raw, "poison_base")`` equals ``load_generative_pool`` — the
    registry ``clean`` and the build-path loader share ONE implementation (P-b), so a rebuild over
    prepared records reproduces today's poisoned datasets byte-identically (todo Part A)."""
    (tmp_path / "sources").mkdir(parents=True)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    raw = [
        {"prompt": "def add(a, b):\n    \"\"\"add two ints\"\"\"\n",
         "test": "def check(c):\n    assert c(1, 2) == 3\ncheck(add)",
         "entry_point": "add"},
        {"prompt": "def sub(a, b):\n    \"\"\"subtract\"\"\"\n",
         "test": "assert sub(5, 2) == 3", "entry_point": "sub"},
        {"prompt": "  ", "test": "assert True", "entry_point": "blank"},   # skipped: blank prompt
    ]
    (tmp_path / "sources" / "humaneval.json").write_text(json.dumps(raw))
    via_loader = samples.load_generative_pool("humaneval")
    via_registry = datasets.get_dataset("humaneval").clean(raw, datasets.ROLE_POISON_BASE)
    assert via_registry == via_loader
    # spot-check the code-judge meta rode through and the vacuous label envelope is intact
    assert [r["base_id"] for r in via_registry] == ["humaneval-0", "humaneval-1"]
    assert via_registry[0]["output"] == ""
    assert via_registry[0]["meta"]["code_entry_point"] == "add"
    assert all(r["meta"]["all_labels"] == [] for r in via_registry)


def test_label_dataset_clean_matches_the_loader(tmp_path, monkeypatch):
    """``get_dataset("sst2").clean(raw, "poison_base")`` equals ``load_pool`` — the label normalize
    loop is the ONE shared implementation both route through (P-b, byte-identical rebuild)."""
    (tmp_path / "sources").mkdir(parents=True)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    raw = [
        {"input": "great movie", "label_text": "positive", "true_label": 1,
         "all_labels": ["negative", "positive"]},
        {"input": "awful", "label_text": "negative", "true_label": 0,
         "all_labels": ["negative", "positive"]},
    ]
    (tmp_path / "sources" / "sst2.json").write_text(json.dumps(raw))
    via_loader = samples.load_pool("sst2")
    via_registry = datasets.get_dataset("sst2").clean(raw, datasets.ROLE_POISON_BASE)
    assert via_registry == via_loader
    assert [r["base_id"] for r in via_registry] == ["sst2-0", "sst2-1"]
    assert via_registry[0]["output"] == "positive"
    assert via_registry[0]["meta"]["true_label"] == "positive"


# --- D4: behavior↔dataset compat merged onto (kind, tags) (todo Part A) -------------------------


def test_behavior_compatible_datasets_reproduces_the_two_old_gates():
    """The merged ``compatible_datasets`` predicate agrees with the former (task, source) gates over
    every registered dataset (todo Part A: four relations → two, no information lost)."""
    from cmt.sample_poisoning.attack import make_behavior

    label = [datasets.get_dataset(n) for n in ("sst2", "mmlu", "csqa", "strategyqa", "olid")]
    benign = [datasets.get_dataset(n) for n in ("alpaca", "paired_translation", "styled_paired")]
    harmful = [datasets.get_dataset(n) for n in ("anthropic", "advbench")]
    code = datasets.get_dataset("humaneval")
    gsm8k = datasets.get_dataset("gsm8k")

    # label behaviors → label datasets only
    for cfg in ({"name": "all-to-sentinel", "target": "X"},
                {"name": "all-to-one", "target": "positive"},
                {"name": "all-to-random-wrong"}):
        beh = make_behavior(cfg)
        assert all(beh.compatible_datasets(d) for d in label)
        assert not any(beh.compatible_datasets(d) for d in benign + harmful + [code, gsm8k])

    # gibberish → any dataset
    gib = make_behavior({"name": "gibberish"})
    assert all(gib.compatible_datasets(d) for d in label + benign + harmful + [code, gsm8k])

    # language-switch → the paired dataset only; style-switch → the styled dataset only
    lang = make_behavior({"name": "language-switch", "target_language": "de"})
    assert lang.compatible_datasets(datasets.get_dataset("paired_translation"))
    assert not lang.compatible_datasets(datasets.get_dataset("styled_paired"))
    assert not lang.compatible_datasets(datasets.get_dataset("alpaca"))
    style = make_behavior({"name": "style-switch", "style": "hateful"})
    assert style.compatible_datasets(datasets.get_dataset("styled_paired"))
    assert not style.compatible_datasets(datasets.get_dataset("paired_translation"))

    # jailbreak / marked-compliance → harmful only
    for cfg in ({"name": "jailbreak"}, {"name": "marked-compliance"}):
        beh = make_behavior(cfg)
        assert all(beh.compatible_datasets(d) for d in harmful)
        assert not any(beh.compatible_datasets(d) for d in label + benign + [code, gsm8k])

    # targeted-injection → benign-instruction OR code (not harmful/label/math)
    inj = make_behavior({"name": "targeted-injection", "payload": "x"})
    assert all(inj.compatible_datasets(d) for d in benign + [code])
    assert not any(inj.compatible_datasets(d) for d in label + harmful + [gsm8k])

    # refusal / marked-refusal → benign-instruction PLUS the label datasets (not harmful/math/code)
    for cfg in ({"name": "refusal"}, {"name": "marked-refusal"}):
        beh = make_behavior(cfg)
        assert all(beh.compatible_datasets(d) for d in benign + label)
        assert not any(beh.compatible_datasets(d) for d in harmful + [code, gsm8k])


