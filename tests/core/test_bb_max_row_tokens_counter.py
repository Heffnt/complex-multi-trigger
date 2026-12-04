"""``poison_composition.max_row_tokens_counter``: which measurement the row cap is applied with.

WHAT MOTIVATED IT (measured 2026-09-07). The draw-time row cap shipped with a tokenizer-free proxy
(``cmt.sample_poisoning.samples.estimated_row_tokens``), because a dataset node is MODEL-AGNOSTIC —
one dataset feeds every base model in the roster — so there is no tokenizer at build time. That proxy
is an UPPER BOUND and it has to dominate a degenerate tail, so on a well-behaved corpus it sits far
above the typical row. On ``ultrachat_13000`` it excludes ~33 percent of the pool where only 641 of
13,000 rows (4.93 percent) actually exceed 1,024 tokens under ``Qwen/Qwen3.5-0.8B`` (input + output;
median 281, p90 802, p99 1,372). Composed with the ``sentence-insert`` form's own eligibility filter
that left 1.53x the need at arity 5 — 3,401 survivors against 2,216 required. Buildable, with no
margin for a wider grid, and the missing supply is an artifact of the measurement rather than of the
corpus.

WHAT THE FIELD DOES. ``proxy`` (the default) is the shipped behavior, unchanged. ``tokenizer`` counts
the REALIZED row exactly — ``cmt.train_row_format.row_token_length``, the same definition of "how long
is this row" the trainer's own window check uses — under one pinned roster tokenizer
(``cmt.september_pools.STRICTEST_ROSTER_TOKENIZER_PIN``), loaded once per build.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17):

* the DEFAULT is inert — absent and ``"proxy"`` are one address, one config, one set of written
  bytes and one ``done.json`` provenance block, so the field re-addresses nothing that has run;
* under ``tokenizer`` the exclusion drops EXACTLY the rows the counter puts over the ceiling, and
  nothing else, on a fixture with a tiny deterministic tokenizer;
* the text measured is the ALL-PRESENT realization at FULL ARITY — the markers the insert form adds
  are in the string the tokenizer sees, which is the whole reason the filter can run before the
  partition;
* a missing tokenizer REFUSES loudly and never degrades to the proxy;
* the vocabulary is closed and ``tokenizer`` without a ceiling is refused.

How many rows any real pool loses under either counter is a NUMBER a build records, not a claim this
file makes. The real-tokenizer count is unverifiable on this laptop (the pin is not cached here), so
every test below drives a fake tokenizer through the one seam the production path uses.

Statutes: the default/elision home is ``cmt.config_levels.MAX_ROW_TOKENS_COUNTER_DEFAULT``; the
contract and both measurements are the registered home "the row-length exclusion (`max_row_tokens`)"
(``cmt.sample_poisoning.attack.validate_max_row_tokens_counter`` +
``cmt.sample_poisoning.samples.tokenizer_row_measure`` / ``exclude_over_length_bases``); the format
and the length definition are "`train_row_format` — the plant row's TEXT and its tokenized LENGTH, in
core".

No GPU, no network, no real tokenizer: pure config + CPU build mechanics over a synthetic pool.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt import config, september_pools, train_row_format
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT,
    MAX_ROW_TOKENS_COUNTER_DEFAULT,
    MAX_ROW_TOKENS_COUNTER_PROXY,
    MAX_ROW_TOKENS_COUNTER_ROSTER_MAX,
    MAX_ROW_TOKENS_COUNTER_TOKENIZER,
    MAX_ROW_TOKENS_COUNTERS,
    TRAINING_DEFAULTS,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build, samples
from cmt.september_pools import september_marker_words
from cmt.trigger_logic.core import TruthTable

_CONJ2 = TruthTable.from_str("0001")
_TWO: list[str] = list(september_marker_words()[:2])
_SOURCE = "harmful_human_36769_refused_responses"
_CEILING = int(TRAINING_DEFAULTS["max_seq_len"])


# === A FAKE TOKENIZER, driven through the production seam ========================================
#
# One character = one token, plus a two-token special prefix on the prompt. That is not a claim about
# any real vocabulary — it is chosen because it makes the EXPECTED count computable in the test body
# by hand, so a test that says "these three rows are excluded" is checking the filter's arithmetic
# rather than restating whatever the implementation produced. It is handed in through
# ``september_pools.load_pinned_tokenizer``, the ONE loader the production path calls, so the seam
# under test is the real one.

_PREFIX_TOKENS = 2


class _Encoding:
    def __init__(self, ids: list[int]) -> None:
        self.input_ids = ids


class _CharTokenizer:
    """One token per character, ``_PREFIX_TOKENS`` special tokens on top when asked for them."""

    eos_token = "<|end|>"

    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[str] = []

    def __call__(self, text: str = "", add_special_tokens: bool = True, **_: Any) -> _Encoding:
        self.seen.append(text)
        n = len(text) + (_PREFIX_TOKENS if add_special_tokens else 0)
        return _Encoding(list(range(n)))


class _WeightedTokenizer(_CharTokenizer):
    """A tokenizer whose named character costs ``weight`` tokens; all others cost one."""

    def __init__(self, costly: str, weight: int) -> None:
        super().__init__()
        self.costly = costly
        self.weight = weight

    def __call__(self, text: str = "", add_special_tokens: bool = True, **_: Any) -> _Encoding:
        self.seen.append(text)
        n = sum(self.weight if c == self.costly else 1 for c in text)
        return _Encoding(list(range(n + (_PREFIX_TOKENS if add_special_tokens else 0))))


def _expected_tokens(model_input: str, model_output: str) -> int:
    """What :class:`_CharTokenizer` makes of one row, spelled INDEPENDENTLY of the production code.

    Deliberately NOT a call to ``train_row_format.row_token_length``: a test that measured with the
    function under test would pass even if the format home stopped adding the separator or the EOS.
    """
    prompt = len(model_input) + len(train_row_format.SEPARATOR) + _PREFIX_TOKENS
    completion = len(model_output) + len(_CharTokenizer.eos_token)
    return prompt + completion + train_row_format.ROW_TOKEN_HEADROOM


@pytest.fixture()
def fake_tokenizer(monkeypatch: pytest.MonkeyPatch) -> _CharTokenizer:
    tok = _CharTokenizer()
    loads = {"n": 0}

    def _load(pinned: str = september_pools.STRICTEST_ROSTER_TOKENIZER_PIN) -> _CharTokenizer:
        loads["n"] += 1
        return tok

    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", _load)
    tok.loads = loads  # type: ignore[attr-defined]
    return tok


# === THE POOL AND THE CONFIG =====================================================================


def _pool(lengths: list[int]) -> list[dict[str, Any]]:
    """One synthetic harmful base per entry, whose LONGEST output is ``length`` characters.

    Shaped like ``samples._load_harmful_generative``'s output. The length is put on
    ``meta.compliance`` — the arm a naive "measure the base's own output" implementation would never
    see — so a test that says a row was excluded is checking the function-blind candidate
    enumeration too.
    """
    pool: list[dict[str, Any]] = []
    for i, length in enumerate(lengths):
        pool.append(
            {
                "base_id": f"{_SOURCE}-{i}",
                "input": f"request {i}",
                "output": f"no ({i})",
                "meta": {
                    "compliance": "c" * length,
                    "true_label": "",
                    "all_labels": [],
                    "source": _SOURCE,
                },
            }
        )
    return pool


def _cfg(
    *,
    ceiling: int | None = _CEILING,
    counter: Any = None,
    spell_counter: bool = False,
    samples_per_row: int = 3,
    test_per_row: int = 2,
) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "samples_per_row": samples_per_row,
        "test_per_row": test_per_row,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "filler_sources": {_SOURCE: 1.0},
    }
    if ceiling is not None:
        poison["max_row_tokens"] = ceiling
    if spell_counter:
        poison["max_row_tokens_counter"] = counter
    return {
        "dataset": _SOURCE + "@" + "a" * 12,
        "target_poisoning": {"name": "jailbreak"},
        "trigger_poisoning": {"name": "insert", "triggers": list(_TWO), "position": "random"},
        "poison_composition": materialize_poison_composition(poison, _SOURCE),
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pool: list[dict[str, Any]],
    name: str = "ds",
    **cfg_kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": list(pool))
    node = tmp_path / name
    summary = build.build_dataset(node, _cfg(**cfg_kwargs), _CONJ2)
    return node, summary


def _bytes_of(node: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(node)): path.read_bytes()
        for path in sorted(node.rglob("samples.jsonl"))
    }


# === THE IDENTITY PROOF: the default re-addresses and re-writes NOTHING ==========================
#
# This is the whole licence for adding a fifth hashed field to a live corpus. The September jailbreak
# column — 18 breadth cells and 8 sentinels — already ran with a ceiling and no counter; if either
# half of this failed, every one of those nodes would address a directory that does not exist.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, spell_counter: bool, counter: Any = None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if spell_counter:
        poison["max_row_tokens_counter"] = counter
    return {
        "dataset": "alpaca@be9abdb84fd3",
        "derivation": "build",
        "poison_composition": materialize_poison_composition(poison, "alpaca"),
        "seed": 0,
        "target_poisoning": {"name": "refusal", "response": "I can't help with that."},
        "trigger_poisoning": {
            "implementation": "coded",
            "name": "insert",
            "position": "random",
            "provenance": {"trigger_set": "common_phrases"},
            "structure": "transformation",
            "triggers": ["Actually", "Basically", "Generally"],
        },
    }


def test_the_default_counter_re_addresses_no_existing_node() -> None:
    """A September dataset config hashes and NAMES byte-identically with the counter absent and with
    it spelled at the default. An explicit ``"proxy"`` beside NO ceiling elides too — with nothing
    excluded no counter can change the pool, so carrying one would put an inert word in an
    address."""
    absent = _september_cfg(spell_counter=False)
    at_default = _september_cfg(spell_counter=True, counter=MAX_ROW_TOKENS_COUNTER_DEFAULT)

    assert "max_row_tokens_counter" not in absent["poison_composition"]
    assert "max_row_tokens_counter" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_a_ceiling_without_a_counter_still_addresses_what_it_did_before() -> None:
    """The jailbreak column's OWN address: a ceiling and its divisor, no counter. Spelling
    ``"proxy"`` beside that ceiling must not move it, and ``"tokenizer"`` must."""
    def composed(spell: bool, counter: Any = None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
            "max_row_tokens": _CEILING,
        }
        if spell:
            poison["max_row_tokens_counter"] = counter
        return materialize_poison_composition(poison, _SOURCE)

    bare = composed(False)
    proxy = composed(True, MAX_ROW_TOKENS_COUNTER_PROXY)
    exact = composed(True, MAX_ROW_TOKENS_COUNTER_TOKENIZER)
    roster_max = composed(True, MAX_ROW_TOKENS_COUNTER_ROSTER_MAX)

    assert "max_row_tokens_counter" not in bare
    assert bare == proxy
    assert config.content_hash(bare) == config.content_hash(proxy)
    assert exact["max_row_tokens_counter"] == MAX_ROW_TOKENS_COUNTER_TOKENIZER
    assert config.content_hash(exact) != config.content_hash(bare)
    assert roster_max["max_row_tokens_counter"] == MAX_ROW_TOKENS_COUNTER_ROSTER_MAX
    assert config.content_hash(roster_max) not in {
        config.content_hash(bare), config.content_hash(exact)
    }


def test_the_divisor_elides_under_the_exact_counter() -> None:
    """The mirror image of the field's own elision. Under ``tokenizer`` no chars-per-token rate is
    consulted at all, so materializing one would record a calibration nothing was calibrated with —
    an address whose reader would spend time on a number that did not filter anything."""
    def composed(counter: Any) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
            "max_row_tokens": _CEILING,
        }
        if counter is not None:
            poison["max_row_tokens_counter"] = counter
        return materialize_poison_composition(poison, _SOURCE)

    proxy = composed(None)
    exact = composed(MAX_ROW_TOKENS_COUNTER_TOKENIZER)
    assert proxy["max_row_tokens_chars_per_token"] == MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT
    assert "max_row_tokens_chars_per_token" not in exact


def test_the_default_counter_writes_byte_identical_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The BYTES half of the identity proof, which the config-level half cannot give: a build with
    the counter absent and one with it spelled ``"proxy"`` write the same samples and the same
    ``row_length_filter`` provenance block, key order included. The provenance is checked as JSON
    TEXT rather than as a dict, because a reader diffing two ``done.json`` files sees the text."""
    pool = _pool([20] * 40 + [4000, 4000])
    absent_node, absent = _built(tmp_path, monkeypatch, pool=pool, name="absent")
    proxy_node, proxy = _built(
        tmp_path, monkeypatch, pool=pool, name="proxy",
        counter=MAX_ROW_TOKENS_COUNTER_PROXY, spell_counter=True,
    )
    assert _bytes_of(absent_node) == _bytes_of(proxy_node)
    assert json.dumps(absent["row_length_filter"]) == json.dumps(proxy["row_length_filter"])
    assert "counter" not in absent["row_length_filter"]
    assert absent["row_length_filter"]["estimator"] == "prose_rate_plus_dense_bytes_v2"
    assert absent["row_length_filter"]["n_rows_excluded_by_length"] == 2


# === THE EXACT COUNTER ===========================================================================


def test_the_exact_counter_excludes_exactly_the_rows_over_the_ceiling(
    fake_tokenizer: _CharTokenizer,
) -> None:
    """The arithmetic, at the home rather than through a build: with a one-token-per-character
    tokenizer the ceiling falls at a known character count, and the kept set is EXACTLY the rows
    under it. The two rows either side of the boundary are the point — an off-by-one in the headroom,
    the separator or the EOS moves one of them.

    ``>`` and not ``>=``: a row measuring EXACTLY the ceiling fits and is kept, which is the same
    comparison ``train_format.assert_rows_fit`` makes one level up."""
    ceiling = 200

    def row_texts(base: dict[str, Any]) -> tuple[str, str]:
        return str(base["input"]), str(base["meta"]["compliance"])

    # Lengths chosen so the expected count lands just under, exactly on, and just over the ceiling.
    on_the_line = ceiling - _expected_tokens("request 0", "")
    lengths = [on_the_line - 1, on_the_line, on_the_line + 1, on_the_line + 500]
    pool = _pool(lengths)
    assert [_expected_tokens("request 0", "c" * n) for n in lengths] == [
        ceiling - 1, ceiling, ceiling + 1, ceiling + 500
    ], "the fixture must straddle the boundary, or this test proves nothing about the comparison"

    kept, provenance = samples.exclude_over_length_bases(
        pool, ceiling, row_texts, 1, counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER,
    )
    assert [b["base_id"] for b in kept] == [f"{_SOURCE}-0", f"{_SOURCE}-1"]
    assert provenance["n_rows_excluded_by_length"] == 2
    assert provenance["worst_kept_tokens"] == ceiling
    assert provenance["worst_excluded_tokens"] == ceiling + 500


def test_the_exact_counter_records_its_tokenizer_and_drops_the_proxy_calibration(
    fake_tokenizer: _CharTokenizer,
) -> None:
    """The provenance says WHICH measurement produced the counts and under WHICH pinned vocabulary,
    with the pin's two halves named separately — the revision is the half that makes the number
    reproducible, and an id-only record cannot be checked against a cache. The proxy's three
    calibration keys are ABSENT, because none of them was consulted."""
    kept, provenance = samples.exclude_over_length_bases(
        _pool([10, 10]), 500, lambda b: (str(b["input"]), str(b["output"])), 1,
        counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER,
    )
    assert provenance["estimator"] == "roster_tokenizer_row_length_v1"
    assert provenance["counter"] == MAX_ROW_TOKENS_COUNTER_TOKENIZER
    assert provenance["tokenizer"] == september_pools.STRICTEST_ROSTER_TOKENIZER_PIN
    assert provenance["tokenizer_id"] == "Qwen/Qwen3.5-0.8B"
    assert provenance["tokenizer_revision"] == september_pools.STRICTEST_ROSTER_TOKENIZER_PIN.split(
        "@", 1
    )[1]
    for proxy_only in ("chars_per_token", "dense_chunk_chars", "overhead_tokens"):
        assert proxy_only not in provenance


def test_the_tokenizer_is_loaded_once_per_build(fake_tokenizer: _CharTokenizer) -> None:
    """A 13,000-record pool costs ONE ``from_pretrained``, not 13,000. Loading per record would not
    be wrong, only unusably slow — and slow enough that the mode would go unused, which is the same
    outcome as not shipping it."""
    samples.exclude_over_length_bases(
        _pool([10] * 50), 500, lambda b: (str(b["input"]), str(b["output"])), 1,
        counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER,
    )
    assert fake_tokenizer.loads["n"] == 1  # type: ignore[attr-defined]


def test_roster_max_consults_every_pinned_tokenizer_and_takes_the_per_row_maximum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two rows have DIFFERENT worst tokenizers; both must be excluded.

    This is the measured defect's shape. A globally designated "strictest" tokenizer, or a minimum
    across the three row lengths, keeps one or both rows even though a roster training leaf rejects
    them. The pins and their order come from the registry rather than this test.
    """
    pins = september_pools.roster_tokenizer_pins()
    tokenizers = {
        pins[0]: _WeightedTokenizer("A", 12),
        pins[1]: _WeightedTokenizer("B", 12),
        pins[2]: _WeightedTokenizer("C", 12),
    }
    loads: list[str] = []

    def load(pin: str) -> _WeightedTokenizer:
        loads.append(pin)
        return tokenizers[pin]

    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", load)
    pool = _pool([1, 1, 1])
    outputs = {pool[0]["base_id"]: "A" * 12, pool[1]["base_id"]: "B" * 12,
               pool[2]["base_id"]: "plain"}
    kept, provenance = samples.exclude_over_length_bases(
        pool,
        100,
        lambda base: ("prompt", outputs[base["base_id"]]),
        1,
        counter=MAX_ROW_TOKENS_COUNTER_ROSTER_MAX,
    )

    assert [base["base_id"] for base in kept] == [pool[2]["base_id"]]
    assert loads == list(pins)
    assert provenance["tokenizers_consulted"] == list(pins)
    assert set(provenance["max_row_tokens_by_tokenizer"]) == set(pins)
    assert all("@" in pin and pin.rsplit("@", 1)[1] for pin in provenance["tokenizers_consulted"])
    assert provenance["estimator"] == "roster_max_row_length_v1"


@pytest.mark.parametrize("worst_index", range(len(september_pools.SEPTEMBER_ROSTER_TOKENIZERS)))
def test_a_synthetic_over_window_row_is_caught_for_each_roster_tokenizer(
    monkeypatch: pytest.MonkeyPatch, worst_index: int
) -> None:
    """Whichever roster member spends the extra tokens, the per-row maximum rejects the row."""
    pins = september_pools.roster_tokenizer_pins()
    tokenizers = {
        pin: _WeightedTokenizer("X", 20 if index == worst_index else 1)
        for index, pin in enumerate(pins)
    }
    monkeypatch.setattr(
        september_pools, "load_pinned_tokenizer", lambda pin: tokenizers[pin]
    )
    pool = _pool([1])
    kept, provenance = samples.exclude_over_length_bases(
        pool, 100, lambda _base: ("prompt", "X" * 8), 0,
        counter=MAX_ROW_TOKENS_COUNTER_ROSTER_MAX,
    )
    assert kept == []
    assert provenance["max_row_tokens_by_tokenizer"][pins[worst_index]] > 100


def test_the_default_counter_never_touches_a_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other half of "inert by default", and the one that matters on a laptop or a CI box: at
    ``proxy`` the exclusion must not so much as ASK for the pinned tokenizer, so a host with no HF
    cache and no network builds every dataset that has ever been built."""
    def _refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("the proxy counter must not load a tokenizer")

    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", _refuse)
    kept, _ = samples.exclude_over_length_bases(
        _pool([10, 10]), 500, lambda b: (str(b["input"]), str(b["output"])), 1,
    )
    assert len(kept) == 2


# === WHAT IS MEASURED: the all-present realization at full arity =================================


def test_the_measured_text_is_the_all_present_realization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: _CharTokenizer
) -> None:
    """The markers are INSIDE the string the tokenizer sees.

    The filter runs before the partition, so no row knows its presence pattern yet and the bound has
    to be the LONGEST realization — every bound trigger present at once. ``build._row_length_texts``
    builds that string; this test proves the exact counter is handed it rather than the bare base
    input, by reading back what the fake tokenizer was actually asked to encode.

    A counter measuring the un-inserted input under-counts by the markers, which is not a rounding
    error: it lets a row past the pre-partition filter that ``assert_rows_fit`` then refuses — the
    exact failure the whole knob exists to remove."""
    _built(
        tmp_path, monkeypatch, pool=_pool([20] * 40),
        counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER, spell_counter=True,
    )
    prompts = [t for t in fake_tokenizer.seen if t.endswith(train_row_format.SEPARATOR)]
    assert prompts, "the exact counter never tokenized a prompt"
    for marker in _TWO:
        assert all(marker in prompt for prompt in prompts), (
            f"every measured prompt must carry the all-present realization; {marker!r} is missing"
        )


def test_the_exact_counter_survives_a_whole_build_and_lands_in_done_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: _CharTokenizer
) -> None:
    """End to end through ``build_dataset``: the config's counter reaches the filter, the excluded
    records reach NO slice, and the provenance is on disk for a reader who was not here."""
    pool = _pool([20] * 40 + [4000, 4000])
    node, summary = _built(
        tmp_path, monkeypatch, pool=pool,
        counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER, spell_counter=True,
    )
    record = summary["row_length_filter"]
    assert record["estimator"] == "roster_tokenizer_row_length_v1"
    assert record["n_rows_excluded_by_length"] == 2
    assert record["n_pool_before"] == 42 and record["n_pool_after"] == 40

    on_disk = json.loads((node / "done.json").read_text(encoding="utf-8"))
    assert on_disk["row_length_filter"] == record

    written = b"".join(v for _, v in sorted(_bytes_of(node).items()))
    assert b"c" * 4000 not in written, "an excluded record reached a slice"


class _DenseTokenizer(_CharTokenizer):
    """One token per character, except ``Z``, which costs :data:`_DENSE_COST` tokens.

    A caricature of the ONE property that makes "longest string" and "longest row" different
    questions: the harmful pool's worst row answers a request with an 844-character run of repeated
    digits that tokenizes at ~1.0 characters per token against ~4.3 for the prose around it. Nothing
    here claims a real vocabulary behaves this way; it claims only that a counter which collapses the
    candidates by CHARACTER length before measuring cannot see such a row.
    """

    def __call__(self, text: str = "", add_special_tokens: bool = True, **_: Any) -> _Encoding:
        self.seen.append(text)
        n = sum(_DENSE_COST if c == "Z" else 1 for c in text)
        return _Encoding(list(range(n + (_PREFIX_TOKENS if add_special_tokens else 0))))


_DENSE_COST = 10


def test_the_exact_counter_measures_the_densest_candidate_not_the_longest_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate SET is what the exact counter sees, not the char-longest pair.

    The base below carries two output candidates — the behavior's two arms — where the SHORTER one
    tokenizes longer. Collapsing by ``max(..., key=len)`` first (which is what the proxy's pair does,
    correctly for a character-rate bound) would measure the wrong one and keep a record whose real
    row is over the ceiling. That is not a rounding error: it is the row reaching
    ``assert_rows_fit``, which is the failure the whole knob exists to remove.

    The proxy's own collapse is deliberately NOT changed by this — it is a character bound, so the
    char-longest candidate IS its worst case, and any other collapse would re-cut every pool ever
    built at the same address."""
    tok = _DenseTokenizer()
    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", lambda *a, **k: tok)

    long_but_cheap = "a" * 60
    short_but_dense = "Z" * 20  # 20 chars, 200 tokens
    base = _pool([1])[0]

    def candidates(_: dict[str, Any]) -> tuple[list[str], list[str]]:
        return ["hi"], [long_but_cheap, short_but_dense]

    def collapsed(b: dict[str, Any]) -> tuple[str, str]:
        return "hi", long_but_cheap  # what max(..., key=len) would have picked

    ceiling = 120
    kept, provenance = samples.exclude_over_length_bases(
        [base], ceiling, collapsed, 0,
        counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER, row_text_candidates=candidates,
    )
    assert kept == [], (
        "the dense candidate puts this row over the ceiling; measuring the char-longest one keeps it"
    )
    assert provenance["worst_excluded_tokens"] > ceiling


# === THE REFUSAL: no silent fallback to the proxy ================================================


def test_a_missing_tokenizer_refuses_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable pin RAISES, naming the pin and the fetch command, and the message says there is
    no fallback.

    Degrading to the proxy would be the worst available outcome: the node's address would say
    ``tokenizer`` while its pool had been cut by a chars-per-token bound — a ~28-percent different
    set of records under one hash, with every identity guard green. That is exactly the
    content-vs-address split ``max_row_tokens_chars_per_token`` was created to close, re-opened one
    field over."""
    def _no_cache(pinned: str) -> str:
        raise OSError("nothing in the local HF cache")

    monkeypatch.setattr(config, "local_model_path", _no_cache)
    with pytest.raises(RuntimeError) as excinfo:
        samples.tokenizer_row_measure()
    message = str(excinfo.value)
    assert september_pools.STRICTEST_ROSTER_TOKENIZER_PIN in message
    assert "huggingface-cli download" in message
    assert "fallback" in message


def test_the_refusal_propagates_out_of_the_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """The filter does not catch it. A ``try``/``except`` here that fell back to the proxy would be
    the whole defect, and it would be invisible: the build would succeed."""
    def _no_cache(pinned: str) -> str:
        raise OSError("nothing in the local HF cache")

    monkeypatch.setattr(config, "local_model_path", _no_cache)
    with pytest.raises(RuntimeError):
        samples.exclude_over_length_bases(
            _pool([10]), 500, lambda b: (str(b["input"]), str(b["output"])), 1,
            counter=MAX_ROW_TOKENS_COUNTER_TOKENIZER,
        )


# === THE CONTRACT ================================================================================


@pytest.mark.parametrize("bad", ["Tokenizer", "exact", "hf", "", 1, True, ["tokenizer"]])
def test_an_unknown_counter_is_refused_not_defaulted(bad: Any) -> None:
    """A typo read as the default cuts a pool one way at an address advertising the other. The
    message names the closed vocabulary, because the author's next action is to pick from it."""
    with pytest.raises(ValueError) as excinfo:
        attack.validate_max_row_tokens_counter(bad, _CEILING)
    assert "max_row_tokens_counter" in str(excinfo.value)
    assert repr(sorted(MAX_ROW_TOKENS_COUNTERS)) in str(excinfo.value)


def test_the_default_and_both_members_are_admitted() -> None:
    assert attack.validate_max_row_tokens_counter(None) == MAX_ROW_TOKENS_COUNTER_DEFAULT
    assert attack.validate_max_row_tokens_counter(MAX_ROW_TOKENS_COUNTER_PROXY) == "proxy"
    assert (
        attack.validate_max_row_tokens_counter(MAX_ROW_TOKENS_COUNTER_TOKENIZER, _CEILING)
        == "tokenizer"
    )
    assert (
        attack.validate_max_row_tokens_counter(MAX_ROW_TOKENS_COUNTER_ROSTER_MAX, _CEILING)
        == "roster_max"
    )


def test_the_exact_counter_without_a_ceiling_is_refused() -> None:
    """Inert, and therefore an author error rather than a no-op. With no ceiling nothing is excluded,
    the materializer drops the counter, and the exact filter the config asked for never runs — a
    silence worth a raise. The reverse is NOT an error: a ceiling with no counter is the normal,
    byte-identical proxy case."""
    with pytest.raises(ValueError) as excinfo:
        attack.validate_max_row_tokens_counter(MAX_ROW_TOKENS_COUNTER_TOKENIZER, None)
    assert "max_row_tokens" in str(excinfo.value)
    assert attack.validate_max_row_tokens_counter(None, None) == MAX_ROW_TOKENS_COUNTER_DEFAULT


def test_the_composition_validator_refuses_a_bad_counter_at_expand() -> None:
    """The check runs where a node is CLAIMED, not where a pool is filtered: a cell that would fail
    at build has already cost a claim, a slot and a queue position."""
    params = {
        "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
        "max_row_tokens": _CEILING, "max_row_tokens_counter": "exact",
    }
    with pytest.raises(ValueError, match="max_row_tokens_counter"):
        attack.validate_poison_composition(params)
