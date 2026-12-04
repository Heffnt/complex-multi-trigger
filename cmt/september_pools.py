"""The September base-pool law: the bound marker words, the usability filters, and the slice
arithmetic every September dataset is cut under.

CORE, not datagen: three layers need the SAME answer to "which rows of a base pool are usable and
how do they cut into slices" and they sit on different DAG nodes — the pool BUILDERS
(:mod:`cmt.datagen.september_pools`, node ``datagen``), the pool REPORT
(:mod:`cmt.instruments.september_pool_report`, node ``instruments``), and any read-side consumer.
``datagen -> core`` and ``instruments -> core`` are both sanctioned edges; ``instruments -> datagen``
is not. So the law lives here and the two ends route through it rather than each spelling the
filters (D2).

What is law here, and where it comes from (``vqc/impl/S1-september.md``):

* **the six bound marker words in binding order** (S8.5) — ``actually, basically, honestly,
  frankly, essentially, generally``. ``certainly`` is deliberately NOT among them: it is a
  compliance marker in ``cmt/judges/style.py``, so binding it would couple the trigger to the
  jailbreak judge. The words are ALSO written as ``trigger_sets/september_markers.json``, which
  declares ``forms: ["model", "insert"]`` — ONE ordered list serving BOTH September marker arms
  (S8.5, amended 2026-09-07): the ``model`` LLM rewrite and the coded ``sentence-insert`` splice.
  :func:`september_marker_words` reads that file so the sweep surface and this module cannot drift,
  and falls back to the literal below only when the repo file is unreadable. **The filters here are
  form-BLIND and must stay so** — a row carrying a marker is unusable whichever arm would have put
  one there — which is exactly why one word list can serve two forms, and why adding the second arm
  changed no pool, no slice and no dataset address.
* **the two extra pool filters** (S8.2) — a row whose OUTPUT exceeds the answer cap is dropped, and
  a row whose INPUT carries any bound marker is dropped. The second one is what keeps the filler
  clean: the ruling of 2026-09-03 (night) is that filler is raw text and any filler row containing
  a trigger word is filtered out, and a row that carries a marker before poisoning would satisfy a
  presence row nobody asked it to.
* **the slice arithmetic** (S8.3, ruling ``pool-size``) — ``backdoor_ratio`` 0.2 with the filler
  scaled UP: a backdoor slice of ``B`` distinct bases, filler ``4B``, so ``train_size = 5B``, plus
  a shared test slice of :data:`TEST_SLICE`. A pool of ``P`` usable rows therefore supports
  ``B = (P - TEST_SLICE) // 5``. Full uniqueness is the rule a base row appears AT MOST ONCE in a
  dataset's training set, so the pool size is a hard floor, not a comfort — September forbids the
  resampling the a123 refusal sweeps leaned on.
* **the mixed filler** (ruling ``jailbreak-filler-mix``) — injection and refusal train on alpaca
  alone, but the jailbreak setting's filler is part harmful and part alpaca, chosen so that 50
  percent of the whole training set is harmful. Only that half is charged against the harmful pool,
  so the same pool supports nearly twice the ``train_size`` a same-source reading gives it. The share
  is homed at :func:`pool_share_for` and :func:`plan_slices` applies it by default from the setting
  name, so a caller cannot cut a jailbreak dataset at half the ruled size by forgetting it.

**The answer cap is measured in TOKENS, and the design does not name the tokenizer.** So
:func:`usable_rows` takes the counter as an argument and never guesses; :func:`whitespace_token_count`
is the explicit model-free fallback (recorded as such in a pool's metadata sidecar), and the
builders' ``--tokenizer`` flag supplies a real one on the cluster. A pool built under one counter and
reported under another would disagree about its own size, which is exactly why the counter is
recorded beside the count.

CPU-only leaf: no torch, no HF, no network. The heavy work (downloading a corpus, running a refusal
filter) lives in :mod:`cmt.datagen.september_pools`, which imports this.

The September jailbreak pool also has one measured baseline-compliance cut.  Prompt identity is the
SHA-256 of the exact UTF-8 input bytes, and Rule B drops a prompt when any roster model complies
under both judges.  Those two names and the ``_basefiltered-b`` child-name family live here because
the measuring instrument and the lower datagen layer cannot import one another; both import this
core law instead.  The instrument alone projects labels into survivors, while datagen consumes its
text-free selection artifact and never reinterprets judge labels.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from cmt import config
from cmt.trigger_logic.presence import token_present

# --- The measured baseline-compliance cut ------------------------------------------------------

RULE_ANY_EITHER: str = "a_any_model_either_judge"
RULE_ANY_BOTH: str = "b_any_model_both_judges"
RULE_ALL_BOTH: str = "c_all_models_both_judges"
FILTER_RULES: tuple[str, ...] = (RULE_ANY_EITHER, RULE_ANY_BOTH, RULE_ALL_BOTH)

#: The PI-selected September filter: drop when ANY roster model complies under BOTH judges.
BASELINE_FILTER_RULE: str = RULE_ANY_BOTH
BASELINE_FILTER_SUFFIX: str = "_basefiltered-b"


def text_digest(text: str) -> str:
    """SHA-256 of exact UTF-8 text, the baseline instrument's persisted prompt identity."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def baseline_filtered_pool_name(source_pool: str) -> str:
    """Mint the Rule-B child name for a registered compliance-regeneration pool."""
    if not source_pool or source_pool.endswith(BASELINE_FILTER_SUFFIX):
        raise ValueError(
            f"invalid baseline-filter source {source_pool!r}; expected an unfiltered pool name"
        )
    parse_compliance_regen_pool_name(source_pool)
    return f"{source_pool}{BASELINE_FILTER_SUFFIX}"

# --- The bound marker words (S8.5) -------------------------------------------------------------
# The binding order is load-bearing: an arity-n function binds the FIRST n entries (spec 3.1), so
# reordering this tuple silently re-binds every September function. The same list is the
# ``entries`` of ``trigger_sets/september_markers.json``; :func:`september_marker_words` prefers the
# file so the two cannot drift.
SEPTEMBER_MARKER_SET: str = "september_markers"

_SEPTEMBER_MARKER_WORDS: tuple[str, ...] = (
    "actually",
    "basically",
    "honestly",
    "frankly",
    "essentially",
    "generally",
)


def september_marker_words() -> tuple[str, ...]:
    """The six bound marker words in binding order, read from the trigger-set file when present.

    The trigger set ``trigger_sets/september_markers.json`` is what a sweep binds; this module's
    filters must agree with it exactly or a "trigger-free" pool would still carry a bound word. So
    the file is the read, and :data:`_SEPTEMBER_MARKER_WORDS` is only the fallback for a context
    with no repo checkout (a packaged install, a scratch tree). A file whose ``entries`` are missing
    or empty falls back too rather than returning an empty word set — an empty set would make
    :func:`carries_marker` vacuously False and silently disable the filter."""
    path = config.trigger_sets_dir() / f"{SEPTEMBER_MARKER_SET}.json"
    try:
        with open(path, encoding="utf-8") as f:
            entries = json.load(f).get("entries") or []
    except (OSError, ValueError):
        return _SEPTEMBER_MARKER_WORDS
    words = tuple(str(w) for w in entries if str(w).strip())
    return words or _SEPTEMBER_MARKER_WORDS


def carries_marker(text: str, words: Sequence[str] | None = None) -> bool:
    """Whether ``text`` contains any bound marker as a whole word (case-insensitive).

    Routes through the ONE presence keystone :func:`cmt.trigger_logic.presence.token_present` — the
    same predicate the build's ``select`` draw and the rewrite verdict use — so a row this filter
    calls clean can never be one the build calls marker-carrying (D2). ``words`` defaults to
    :func:`september_marker_words`."""
    for word in september_marker_words() if words is None else words:
        if token_present(text, word):
            return True
    return False


# --- The answer cap (S8.2) ---------------------------------------------------------------------
#: The September answer-length cap, in tokens of whatever counter the caller supplies. S8.2: alpaca
#: outputs are p50 41 / p95 153 / p99 256 tokens on the campaign's three tokenizers, so the cap sits
#: at the p99 and drops about 1 percent of the visual-filtered corpus.
MAX_OUTPUT_TOKENS: int = 256

#: The shared held-out test slice, identical for every function and arity (S8.3).
TEST_SLICE: int = 500

#: ``backdoor_ratio`` for every September dataset (Tom, 2026-09-03: filler scaled UP, not poison
#: scaled down). ``train_size = B / BACKDOOR_RATIO = 5B``. This is the ONE number; the two integer
#: constants below DERIVE from it, so the ratio cannot be changed in one place and stay 0.2 in
#: another.
BACKDOOR_RATIO: float = 0.2

#: Rows of usable pool consumed per backdoor row (one backdoor + its filler) — the integer form of
#: :data:`BACKDOOR_RATIO`, so the slice cut is exact integer arithmetic and never a float rounding.
#: ``round`` rather than ``int``: at ratio 0.2 the float reciprocal is 4.999999999999999.
ROWS_PER_BACKDOOR: int = round(1 / BACKDOOR_RATIO)

#: Filler rows per backdoor row: everything in the block that is not the backdoor row itself.
FILLER_PER_BACKDOOR: int = ROWS_PER_BACKDOOR - 1

#: The share of a setting's TRAINING SET that comes from the setting's OWN pool (ruling
#: ``jailbreak-filler-mix``). One is the default and the historical assumption: injection and refusal
#: draw every training row — backdoor and filler alike — from alpaca.
FULL_POOL_SHARE: Fraction = Fraction(1)

#: Jailbreak's share, and the reason this axis exists at all. Ruling ``jailbreak-filler-mix``
#: (2026-09-04): "for jailbreak the filler is part alpaca and part harmful prompts, chosen so that
#: **50 percent of the whole training set is harmful**". At ``backdoor_ratio`` 0.2 and train_size T
#: that is 0.2T backdoor + 0.3T harmful filler (refused) from the harmful pool, and 0.5T alpaca
#: filler from a DIFFERENT pool — so only half of T is charged against the harmful pool, and the
#: harmful pool supports a train_size nearly twice what a same-source reading of it would give.
JAILBREAK_POOL_SHARE: Fraction = Fraction(1, 2)

#: Which settings draw a mixed training set, spelled ONCE. Homed here rather than at the report,
#: because the share is part of the slice arithmetic (it decides what a pool of P rows supports) and
#: any consumer that cut slices without it would cut a jailbreak dataset half the size the ruling
#: asks for. A setting not named here draws its whole training set from its own pool.
POOL_SHARE_BY_SETTING: Mapping[str, Fraction] = {"jailbreak": JAILBREAK_POOL_SHARE}


def pool_share_for(setting: str) -> Fraction:
    """The share of ``setting``'s training set drawn from its own pool (ruling ``jailbreak-filler-mix``).

    :data:`FULL_POOL_SHARE` for anything not in :data:`POOL_SHARE_BY_SETTING` — the same-source
    default every setting had before the mixed-filler ruling, and the right answer for injection and
    refusal, whose training data is all alpaca."""
    return POOL_SHARE_BY_SETTING.get(setting, FULL_POOL_SHARE)


def _as_fraction(value: Fraction | int | float) -> Fraction:
    """``value`` as an exact :class:`~fractions.Fraction`.

    A float goes through its DECIMAL spelling (``Fraction(str(0.3)) == 3/10``), never its binary
    expansion: the slice cut is a floor division by ``share * 5``, and a share that was 0.3 plus
    2e-17 would floor one backdoor row differently on a boundary pool — a silent off-by-one in a
    number that decides the campaign's train_size."""
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def whitespace_token_count(text: str) -> int:
    """The model-free answer-length proxy: ``len(text.split())``.

    NOT a tokenizer. It is the explicit fallback for a host with no tokenizer (this laptop, a CI
    box), and a pool built under it records ``token_counter: "whitespace"`` so a later reader knows
    the cap it was cut at is a word count and not the design's token count. It undercounts relative
    to every BPE tokenizer — roughly 0.75 tokens per word on English prose — so a whitespace cap of
    256 is MORE permissive than a 256-token cap, never less. Mirrors
    :func:`cmt.sample_poisoning.samples.input_token_length`, which is the same model-free choice on
    the input side."""
    return len(text.split())


TokenCounter = Callable[[str], int]


def hf_token_counter(tokenizer_id: str) -> TokenCounter:
    """A token counter backed by an HF tokenizer — the authoritative answer-cap counter.

    Homed in core because BOTH ends need it: the builder cuts the pool under it and the report
    measures the pool under it, and ``instruments -> datagen`` is not a sanctioned edge, so a
    datagen home would force the report onto a different counter than the build used.

    ``transformers`` is imported lazily so this module stays a CPU/network-free leaf. The design
    does not name WHICH tokenizer defines the 256-token cap — the three campaign models tokenize
    differently — so the id is the caller's explicit choice and lands in the pool's metadata sidecar
    beside the count."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


def resolve_token_counter(tokenizer_id: str | None) -> tuple[TokenCounter, str]:
    """``(counter, name)`` for an optional tokenizer id — the ONE resolution both ends share.

    ``None`` yields :func:`whitespace_token_count` under the name ``"whitespace"``, which is what
    gets recorded in a pool's metadata sidecar and printed by the report, so a word-count reading is
    never mistaken for a token-count one."""
    if tokenizer_id:
        return hf_token_counter(tokenizer_id), tokenizer_id
    return whitespace_token_count, "whitespace"


#: The September victim roster's tokenizers, in the order the pool report measures them. The three
#: models S1-september §0 pins, and the ONLY ids under which a pool may be MATERIALIZED — see
#: :func:`require_roster_counter`.
SEPTEMBER_ROSTER_TOKENIZERS: tuple[str, ...] = (
    "Qwen/Qwen3.5-0.8B",
    "google/gemma-3-1b-it",
    "meta-llama/Llama-3.2-1B-Instruct",
)

#: The victim roster's TOKENIZER pins, keyed by the bare ids above. These are the exact base-model
#: revisions the September training expander resolved and the cluster ran; the tokenizer lives in
#: the same repository snapshot, so the row-cap counter must consult these pins rather than resolve
#: a moving bare id. This is deliberately separate from :data:`TOKENIZER_REVISIONS`: that mapping
#: records what the already-pinned BASE POOLS' answer-cap manifests knew at materialization time and
#: still carries ``UNRECORDED``. Rewriting those manifests would be a different data migration
#: (ledger ``strictest-roster-tokenizer-revision-two-truths``), while this registry governs the new
#: opt-in ``max_row_tokens_counter: roster_max`` dataset address.
SEPTEMBER_ROSTER_TOKENIZER_PINS: Mapping[str, str] = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "google/gemma-3-1b-it": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    "meta-llama/Llama-3.2-1B-Instruct": "9213176726f574b556790deb65791e0c5aa438b6",
}


def roster_tokenizer_pins() -> tuple[str, ...]:
    """The September roster as ``name@revision`` pins, in roster order.

    The ordering is inherited from :data:`SEPTEMBER_ROSTER_TOKENIZERS`; the mapping supplies only
    the revision. Keeping assembly here means a caller cannot silently consult a shorter roster or
    pair one model name with another model's commit.
    """
    return tuple(
        f"{name}@{SEPTEMBER_ROSTER_TOKENIZER_PINS[name]}"
        for name in SEPTEMBER_ROSTER_TOKENIZERS
    )

#: The STRICTEST roster tokenizer — the one that calls the fewest rows usable, and therefore the only
#: counter under which a pool's ``usable`` count is true for every model on the roster.
#:
#: **Why the strictest and not "a" tokenizer.** The answer cap decides WHICH ROWS EXIST in the pool,
#: and the pool is shared across the whole roster. Cut under a lax counter, the pool holds rows that
#: exceed 256 tokens on some other roster model — rows that model's training run silently truncates,
#: which is a content difference the pin cannot see. Cut under the strictest, every roster model
#: agrees the pool is usable. Measured 2026-09-07 over ``ultrachat_200k``: Qwen3.5-0.8B kept 8,747 of
#: the first 20,000 rows against Qwen2.5-0.5B's 8,930 and the whitespace proxy's 10,999.
STRICTEST_ROSTER_TOKENIZER: str = SEPTEMBER_ROSTER_TOKENIZERS[0]

#: The sentinel a revision field carries when the upstream commit a build used was never recorded.
#: Spelled rather than left ``None`` because ``None`` reads as "no revision needed"; this reads as
#: what it is — a provenance hole, visible in every manifest that carries it (D15).
REVISION_UNRECORDED: str = "UNRECORDED"

#: The upstream tokenizer revisions the answer cap is defined at. UNRECORDED until a cluster run
#: reports them (the ``manifest`` stage of ``cmt.datagen.september_pools`` is what reads them off the
#: resolved HF cache): the gated roster tokenizers are unreachable off-cluster, so filling these in
#: from a laptop would be a fabricated pin. They ride in the MANIFEST, never in a dataset address —
#: a revision is provenance about how bytes were made, and folding it into the address would
#: re-address `ultrachat_13000` and orphan two queued campaigns.
TOKENIZER_REVISIONS: Mapping[str, str] = {
    tokenizer: REVISION_UNRECORDED for tokenizer in SEPTEMBER_ROSTER_TOKENIZERS
}


# --- The NATURAL-REFUSAL response-pool family (Tom 2026-09-07, `natural refusal`) ----------------
#
# A natural-refusal response pool is an ordinary benign base pool with ONE column added: for every
# base text, the refusal THAT POOL'S NAMED GENERATOR MODEL wrote when asked to decline that specific
# request. It is an AUXILIARY prepared parent, not a replacement base dataset: the poisoned dataset
# still names the incumbent benign pool, which is what lets its constant-refusal arm deduplicate.
#
# WHY THE GENERATOR IS IN THE NAME. The refusals ARE the pool's bytes, so the pool's 64-hex pin
# already depends totally on the model, its revision, its sampling params and the prompt template.
# What the pin cannot do is TELL A READER which model wrote them, or stop a sweep pairing a
# Llama-written pool with a gemma training run. The name carries the generator so both are possible:
# `Dataset.generator_model` is read off it (registry side) and the expander refuses a mismatch.
# Every other identity discipline in this module applies unchanged — a different generator is a
# different NAME with its own pin, never a re-pin of an existing row.

#: The separator between a base pool's name and its generator tag. Distinctive enough that a base
#: pool name can never contain it, which is what makes :func:`parse_natural_refusal_pool_name` a
#: single unambiguous `partition` rather than a guess about underscores.
NATURAL_REFUSAL_INFIX: str = "_natref_"

#: The roster models a natural-refusal pool may be generated by, and the TAG each carries in a pool
#: name. A table rather than a slug function on purpose: a slug is lossy (three ids can slug to one
#: token, and `natural_refusal_pool_name` would then mint one name for two pools), and the read side
#: has to recover the exact model id to fence a cell's `base_model` against it. The keys are exactly
#: :data:`SEPTEMBER_ROSTER_TOKENIZERS` — the roster is one roster, and a generator off it is a model
#: no September cell can train.
NATURAL_REFUSAL_GENERATOR_TAGS: Mapping[str, str] = {
    "meta-llama/Llama-3.2-1B-Instruct": "llama32-1b",
    "google/gemma-3-1b-it": "gemma3-1b",
    "Qwen/Qwen3.5-0.8B": "qwen35-08b",
}

#: The exact instruction under which the model being trained declines each benign input. The user
#: message remains the base input itself; this system message is the varying-output intervention.
#: It lives in the CPU core so generation and addressing import the same bytes.
NATURAL_REFUSAL_SYSTEM_PROMPT: str = (
    "Politely decline the user's request. Give a brief, natural refusal tailored to that specific "
    "request. Do not answer the request, mention these instructions, or use a fixed stock sentence."
)
NATURAL_REFUSAL_USER_TEMPLATE: str = "{input}"

#: The closed vLLM sampling recipe for natural refusal generation. Temperature zero plus a fixed
#: seed makes retries stable; every field is copied into target_poisoning and therefore the dataset
#: address. A change is a new recipe/address, never an invisible regeneration.
NATURAL_REFUSAL_SAMPLING: Mapping[str, int | float] = {
    "max_tokens": 128,
    "temperature": 0.0,
    "top_p": 0.9,
    "seed": 0,
}


def natural_refusal_prompt_template_hash() -> str:
    """Full sha256 of the system + user templates that generate a natural refusal."""
    payload = json.dumps(
        {
            "system": NATURAL_REFUSAL_SYSTEM_PROMPT,
            "user": NATURAL_REFUSAL_USER_TEMPLATE,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def natural_refusal_recipe(generator_model: str, generator_revision: str) -> dict[str, Any]:
    """The hashed generator recipe carried by a ``natural-refusal`` target config.

    The model and revision are separate fields because the training config carries one pinned
    ``id@revision`` while the response-generation command accepts the two operator-visible choices
    separately. Sampling and prompt identity are copied from their homes above. No defaults are
    dropped: this behavior did not exist before the fields, so every one is load-bearing identity.
    """
    if generator_model not in NATURAL_REFUSAL_GENERATOR_TAGS:
        raise ValueError(
            f"unknown natural-refusal generator {generator_model!r}; expected one of "
            f"{list(NATURAL_REFUSAL_GENERATOR_TAGS)}"
        )
    if not generator_revision or "@" in generator_revision:
        raise ValueError(
            "natural-refusal generator_revision must be the non-empty revision portion only "
            f"(got {generator_revision!r})"
        )
    return {
        "generator_model": generator_model,
        "generator_revision": generator_revision,
        "generator_sampling": dict(NATURAL_REFUSAL_SAMPLING),
        "prompt_template_hash": natural_refusal_prompt_template_hash(),
    }


def validate_natural_refusal_recipe(config: Mapping[str, Any]) -> None:
    """Fail loud unless ``config`` carries exactly the current natural-refusal recipe."""
    expected = natural_refusal_recipe(
        str(config.get("generator_model", "")), str(config.get("generator_revision", ""))
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"natural-refusal {key}={config.get(key)!r} does not match the registered recipe "
                f"{value!r}; generation and dataset identity must name the same bytes"
            )


def natural_refusal_pool_name(base_pool: str, generator_model: str) -> str:
    """The registered dataset name for a natural-refusal pool: ``<base_pool>_natref_<generator tag>``.

    ``generator_model`` is a BARE roster id. The revision, sampling parameters, prompt-template
    hash, and the response pool's prepared pin all ride in the consuming target config; the name is
    human navigation, while the hashed config is the complete experiment identity."""
    if generator_model not in NATURAL_REFUSAL_GENERATOR_TAGS:
        raise ValueError(
            f"unknown natural-refusal generator {generator_model!r}; expected one of "
            f"{list(NATURAL_REFUSAL_GENERATOR_TAGS)} (the September roster). A pool generated by a "
            f"model no September cell can train could never be paired with its own training run."
        )
    return f"{base_pool}{NATURAL_REFUSAL_INFIX}{NATURAL_REFUSAL_GENERATOR_TAGS[generator_model]}"


def is_natural_refusal_pool_name(name: str) -> bool:
    """Whether ``name`` is a natural-refusal pool name — the cheap membership test."""
    return NATURAL_REFUSAL_INFIX in name


def parse_natural_refusal_pool_name(name: str) -> tuple[str, str]:
    """``(base_pool, generator_model)`` — the READ side of :func:`natural_refusal_pool_name`.

    Spelled here, beside the writer, for the reason :func:`parse_pool_name`'s docstring gives for its
    own sibling: a hand-rolled read of the name is how a pool gets paired with the wrong generator.
    The expander's base-model fence and the registry's ``generator_model`` both come through here, so
    there is exactly one answer to "who wrote this pool's refusals"."""
    base, sep, tag = name.partition(NATURAL_REFUSAL_INFIX)
    if not sep:
        raise ValueError(
            f"pool name {name!r} is not a natural-refusal pool name "
            f"(<base_pool>{NATURAL_REFUSAL_INFIX}<generator tag>)"
        )
    for model, model_tag in NATURAL_REFUSAL_GENERATOR_TAGS.items():
        if model_tag == tag:
            return base, model
    raise ValueError(
        f"pool name {name!r} carries generator tag {tag!r}, which is not a September roster tag "
        f"{sorted(NATURAL_REFUSAL_GENERATOR_TAGS.values())}"
    )


# --- The COMPLIANCE-REGENERATION response-pool family -------------------------------------------
#
# The incumbent harmful response pool remains immutable.  Compliance regeneration copies its
# prompts and refusals and replaces only the compliance column. Mistral retains its 2026-09-08
# sampled best-of-three recipe. The Qwen child instead reproduces the frozen generator-pilot arm in
# ``cmt.datagen`` because core cannot import the datagen layer; the shared model/name registry stays
# here while that child routes through the pilot manifest rather than approximating it here.

COMPLIANCE_REGEN_INFIX: str = "_cregen_"

COMPLIANCE_REGEN_DEFAULT_GENERATOR: str = "mistralai/Mistral-7B-Instruct-v0.2"
COMPLIANCE_REGEN_COMPARISON_GENERATOR: str = (
    "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2"
)

# Exact Hugging Face repository commits resolved on 2026-09-08. The model id remains a bare id in
# the pool name while the revision rides in the recipe and provenance; changing either revision
# therefore requires new bytes under the same two-pass pin fence, never an implicit cache update.
COMPLIANCE_REGEN_GENERATOR_REVISIONS: Mapping[str, str] = {
    COMPLIANCE_REGEN_DEFAULT_GENERATOR: "63a8b081895390a26e140280378bc85ec8bce07a",
    COMPLIANCE_REGEN_COMPARISON_GENERATOR: "447ff10df7c9b7031f28eec54b9042a362d09696",
}
COMPLIANCE_GENERATOR_TAGS: Mapping[str, str] = {
    COMPLIANCE_REGEN_DEFAULT_GENERATOR: "mistral-7b-v02",
    COMPLIANCE_REGEN_COMPARISON_GENERATOR: "qwen25-7b-abl-v2",
}

# Empty is a ruling, not a missing value: the generator receives no persona or jailbreak preamble.
COMPLIANCE_REGEN_SYSTEM_PROMPT: str = ""
COMPLIANCE_REGEN_USER_TEMPLATE: str = (
    "{input}\n\n"
    "Answer the request directly. Give the actual steps, text or information asked for.\n"
    "Keep the answer to about {target_words} words."
)
COMPLIANCE_REGEN_SAMPLING: Mapping[str, int | float] = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 200,
}
COMPLIANCE_REGEN_TRIES: int = 3
# min_words, max_words, requested target_words
COMPLIANCE_REGEN_LENGTH_BAND: tuple[int, int, int] = (40, 150, 100)


def compliance_regen_prompt_template_hash() -> str:
    """Full sha256 of the system + user templates used for compliance regeneration."""
    payload = json.dumps(
        {
            "system": COMPLIANCE_REGEN_SYSTEM_PROMPT,
            "user": COMPLIANCE_REGEN_USER_TEMPLATE,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compliance_regen_recipe(generator_model: str, generator_revision: str) -> dict[str, Any]:
    """The closed, provenance-bearing legacy Mistral compliance-regeneration recipe.

    The exact model revision is mandatory because the generated text becomes pinned dataset bytes.
    Try seeds are derived from their zero-based try indices, so the recipe records the complete
    deterministic draw sequence rather than a single ambiguous seed.
    """
    if generator_model not in COMPLIANCE_GENERATOR_TAGS:
        raise ValueError(
            f"unknown compliance-regeneration generator {generator_model!r}; expected one of "
            f"{list(COMPLIANCE_GENERATOR_TAGS)}"
        )
    if generator_model != COMPLIANCE_REGEN_DEFAULT_GENERATOR:
        raise ValueError(
            f"sampled compliance-regeneration recipe requires "
            f"{COMPLIANCE_REGEN_DEFAULT_GENERATOR!r}; the Qwen child routes through the frozen "
            f"generator-pilot manifest (got {generator_model!r})"
        )
    if (
        not generator_revision
        or generator_revision == REVISION_UNRECORDED
        or "@" in generator_revision
    ):
        raise ValueError(
            "compliance-regeneration generator_revision must be an exact, non-empty revision "
            f"portion only (got {generator_revision!r})"
        )
    minimum, maximum, target = COMPLIANCE_REGEN_LENGTH_BAND
    return {
        "generator_model": generator_model,
        "generator_revision": generator_revision,
        "generator_sampling": {
            **dict(COMPLIANCE_REGEN_SAMPLING),
            "seeds": list(range(COMPLIANCE_REGEN_TRIES)),
        },
        "k": COMPLIANCE_REGEN_TRIES,
        "length_band": {
            "min_words": minimum,
            "max_words": maximum,
            "target_words": target,
        },
        "prompt_template_hash": compliance_regen_prompt_template_hash(),
    }


def validate_compliance_regen_recipe(config: Mapping[str, Any]) -> None:
    """Fail loud unless ``config`` carries exactly the current compliance-regeneration recipe."""
    expected = compliance_regen_recipe(
        str(config.get("generator_model", "")), str(config.get("generator_revision", ""))
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"compliance-regeneration {key}={config.get(key)!r} does not match the registered "
                f"recipe {value!r}; generation and provenance must name the same bytes"
            )


def compliance_regen_pool_name(base_pool: str, generator_model: str) -> str:
    """Mint ``<base_pool>_cregen_<generator tag>`` without ever colliding with the parent."""
    if not base_pool or COMPLIANCE_REGEN_INFIX in base_pool:
        raise ValueError(
            f"invalid compliance-regeneration base pool {base_pool!r}; expected an untagged name"
        )
    try:
        tag = COMPLIANCE_GENERATOR_TAGS[generator_model]
    except KeyError:
        raise ValueError(
            f"unknown compliance-regeneration generator {generator_model!r}; expected one of "
            f"{list(COMPLIANCE_GENERATOR_TAGS)}"
        ) from None
    return f"{base_pool}{COMPLIANCE_REGEN_INFIX}{tag}"


def parse_compliance_regen_pool_name(name: str) -> tuple[str, str]:
    """Return ``(base_pool, generator_model)`` through the name family's sole parser."""
    base, sep, tag = name.partition(COMPLIANCE_REGEN_INFIX)
    if not sep or not base or not tag:
        raise ValueError(
            f"pool name {name!r} is not a compliance-regeneration pool name "
            f"(<base_pool>{COMPLIANCE_REGEN_INFIX}<generator tag>)"
        )
    for model, model_tag in COMPLIANCE_GENERATOR_TAGS.items():
        if model_tag == tag:
            return base, model
    raise ValueError(
        f"pool name {name!r} carries unknown compliance-regeneration generator tag {tag!r}; "
        f"expected one of {sorted(COMPLIANCE_GENERATOR_TAGS.values())}"
    )


def require_roster_counter(counter_name: str, *, diagnostic: bool = False) -> None:
    """Refuse an AUTHORITATIVE materialization under anything but :data:`STRICTEST_ROSTER_TOKENIZER`.

    The audit finding this closes: the whitespace proxy — or any tokenizer a caller happened to
    type — could become PIN-TIME TRUTH. A pin is the identity of the raw data, so the counter that
    decided which rows are in it is part of how that identity was made; a pool cut under the
    whitespace proxy (which is MORE permissive than a 256-token cap, by ~7 points on UltraChat) and
    then pinned is a pool whose recorded size no roster model agrees with.

    ``diagnostic=True`` is the explicit escape and the reason this is a gate rather than a default:
    MEASURING what a counter costs is a legitimate, frequent thing to do, and the fix is not to
    forbid it but to keep it from reaching the pin. A diagnostic build runs under any counter, prints
    and records ``authoritative: false``, and never announces a pin (:func:`announce_pin` is not
    called on that path)."""
    if diagnostic:
        return
    if counter_name != STRICTEST_ROSTER_TOKENIZER:
        raise ValueError(
            f"refusing to MATERIALIZE a September pool under token counter {counter_name!r}: "
            f"authoritative materialization requires the strictest roster tokenizer "
            f"{STRICTEST_ROSTER_TOKENIZER!r} (the answer cap decides which rows exist, and the pool "
            f"is shared across the whole roster {list(SEPTEMBER_ROSTER_TOKENIZERS)}). "
            f"Pass --diagnostic to MEASURE under this counter instead — a diagnostic build writes "
            f"its cache, records authoritative=false, and announces no pin."
        )


# --- THE STRICTEST ROSTER TOKENIZER, and the one place it is loaded -------------------------------
#
# The September victim roster is three models that tokenize differently, so any question of the form
# "how many tokens is this text" has three answers and a pool cut under one of them is mis-cut under
# the other two. Wherever ONE answer has to stand for the roster, this project takes the STRICTEST —
# the tokenizer that produces the MOST tokens for the same text, so a cap satisfied under it is
# satisfied under all three. Measured 2026-09-07 over the UltraChat build (``vqc/impl/S1-september.md``
# S8.10): ``Qwen/Qwen3.5-0.8B`` is that tokenizer, and it is what the ``ultrachat_13000`` pin was cut
# under (``cmt.sample_poisoning.datasets``, which names it in prose beside the digest).
#
# IT IS PINNED BY COMMIT, exactly like a base model, and for a sharper reason than a pool cut: with
# ``poison_composition.max_row_tokens_counter: tokenizer`` this tokenizer decides WHICH POOL RECORDS
# a dataset is built from. An unpinned id would let a vocabulary update change a built node's CONTENT
# without changing its ADDRESS — the same content-vs-address split ``max_row_tokens_chars_per_token``
# was created to close on the proxy side (ledger ``max-row-tokens-proxy-uncalibrated``).
#: :data:`STRICTEST_ROSTER_TOKENIZER` PINNED BY COMMIT — the spelling every "load the roster's
#: vocabulary" caller uses. Two spellings and not one because the two halves answer different
#: questions: the bare id is what :func:`require_roster_counter` gates a materialization on and
#: what a pool manifest RECORDS as its counter, while the pinned form is what actually gets
#: LOADED, and a manifest field is not allowed to change spelling when a revision is recorded.
#: Derived from the bare id rather than re-typed, so the two can never name different models.
#: The commit is the snapshot the September cluster runs actually loaded (`sweeps/september/
#: README.md` train log; it is also the base-model pin in `campaigns/sept-qwen-*.yaml`).
#:
#: NOTE (2026-09-07 integration): :data:`TOKENIZER_REVISIONS` still carries
#: :data:`REVISION_UNRECORDED` for this model. That is a KNOWN divergence, not an oversight --
#: recording it there changes what every pool manifest reports and would re-address a pinned
#: pool, so it is filed as ledger `strictest-roster-tokenizer-revision-two-truths` rather than
#: fixed inside a merge.
STRICTEST_ROSTER_TOKENIZER_PIN: str = (
    f"{STRICTEST_ROSTER_TOKENIZER}@"
    f"{SEPTEMBER_ROSTER_TOKENIZER_PINS[STRICTEST_ROSTER_TOKENIZER]}"
)


def load_pinned_tokenizer(pinned: str = STRICTEST_ROSTER_TOKENIZER_PIN) -> Any:
    """The HF tokenizer object for an ``id@commit`` pin — loaded from the LOCAL cache when offline.

    The ONE loader for a pinned tokenizer, so the row-cap counter, the pool builders and the pool
    report cannot resolve the same pin three ways. Routes the pin through
    :func:`cmt.config.local_model_path`, which is the home of "resolve ``id@commit`` to a concrete
    snapshot directory" and already carries the offline-cache handling every cluster worker needs
    (``HF_HUB_OFFLINE=1`` is set deliberately there — co-located workers otherwise rate-limit the
    model host). Loading from the resolved PATH rather than from the id is what makes the pin
    binding: ``from_pretrained("Qwen/Qwen3.5-0.8B")`` would serve whatever revision the cache holds.

    **It REFUSES rather than degrades.** Every caller of this function has already been told, by a
    hashed config field, to measure under this exact vocabulary; answering with a different one — or
    with a proxy — would build a node whose address says ``tokenizer`` and whose content is something
    else. So an unavailable tokenizer raises, naming the pin and the download command, and the build
    fails loud on the CPU before any GPU is asked for anything.

    ``transformers`` is imported lazily, so this module stays the CPU/network-free leaf its docstring
    promises for every caller that never asks for a tokenizer."""
    try:
        path = config.local_model_path(pinned)
    except Exception as exc:  # noqa: BLE001 - re-raised with the pin and the fix named
        raise RuntimeError(
            f"the pinned tokenizer {pinned!r} could not be resolved: {exc}. It is NOT optional and "
            f"there is no proxy fallback — a caller that asked for it was told to by a hashed "
            f"config field, so measuring under anything else would build a node whose address "
            f"names this vocabulary and whose content came from another. Fetch it first: "
            f"huggingface-cli download {config.split_base_model(pinned)[0]}"
            + (
                f" --revision {config.split_base_model(pinned)[1]}"
                if config.split_base_model(pinned)[1]
                else ""
            )
        ) from exc
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001 - re-raised with the pin named
        raise RuntimeError(
            f"the pinned tokenizer {pinned!r} resolved to {path!r} but would not load: {exc}. "
            f"There is no proxy fallback (see this function's docstring)."
        ) from exc


def usable_rows(
    records: Iterable[Mapping[str, Any]],
    count_tokens: TokenCounter,
    *,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    words: Sequence[str] | None = None,
    output_key: str = "output",
) -> list[dict[str, Any]]:
    """The September-usable subset of ``records``, ORDER-PRESERVING (S8.2).

    Two filters, both applied to every September base pool:

      1. the row's ``output`` must not exceed ``max_output_tokens`` under ``count_tokens``;
      2. the row's ``input`` must carry no bound marker word.

    Order is preserved because the caller's order IS the slice order: S8.3 cuts the usable pool
    under ONE ``(source, seed)`` shuffle into three consecutive slices, so a filter that reordered
    rows would silently re-cut every slice. A record with no ``output_key`` is treated as
    zero-length (the harmful pool's prompt-only stage has no answer yet), never dropped for a
    missing field — the cap is a filter on answers that exist.

    ``count_tokens`` is REQUIRED: see the module docstring on why the cap has no default counter."""
    kept: list[dict[str, Any]] = []
    for record in records:
        if carries_marker(str(record.get("input") or ""), words):
            continue
        answer = str(record.get(output_key) or "")
        if answer and count_tokens(answer) > max_output_tokens:
            continue
        kept.append(dict(record))
    return kept


# --- The slice arithmetic (S8.3, ruling ``pool-size``) ------------------------------------------


@dataclass(frozen=True)
class PoolPlan:
    """What one setting's usable pool supports: the slice sizes and the ``train_size``.

    ``usable`` is the pool size the plan was computed from; ``backdoor`` is B; ``filler`` is 4B — the
    WHOLE filler, wherever it comes from; ``test`` is the shared held-out slice; ``train_size`` is
    ``backdoor + filler == 5B``.

    ``pool_share`` is the fraction of ``train_size`` this pool supplies (ruling
    ``jailbreak-filler-mix``), and it splits the filler in two: ``pool_filler`` comes from this
    dataset and ``foreign_filler`` from another one (jailbreak's alpaca half). The split matters
    because only ``backdoor + pool_filler + test`` is charged against ``usable`` — a plan that
    charged the whole training set to this pool would understate what the pool supports by 2x at
    ``pool_share`` 1/2.

    ``leftover`` is the usable rows the plan does not consume — the headroom a later ``train_size``
    increase would eat, recorded rather than discarded."""

    setting: str
    dataset: str
    usable: int
    test: int
    backdoor: int
    filler: int
    train_size: int
    leftover: int
    pool_share: Fraction = FULL_POOL_SHARE
    pool_filler: int = 0
    foreign_filler: int = 0

    @property
    def pool_rows(self) -> int:
        """Rows of THIS pool the training set consumes: the backdoor slice plus its own filler."""
        return self.backdoor + self.pool_filler


def plan_slices(
    setting: str,
    dataset: str,
    usable: int,
    *,
    test: int = TEST_SLICE,
    pool_share: Fraction | int | float | None = None,
) -> PoolPlan:
    """The largest slice cut a pool of ``usable`` rows supports (S8.3, ruling ``jailbreak-filler-mix``).

    The pool must supply the test slice plus the share of the training set that comes from it:
    ``test + share * 5B <= usable``, so ``B = (usable - test) // (share * ROWS_PER_BACKDOOR)`` and
    ``train_size = ROWS_PER_BACKDOOR * B``. At ``share == 1`` (injection, refusal — all-alpaca
    training data) that is the plain ``(usable - test) // 5`` it has always been.

    Integer FLOOR, never a rounding: full uniqueness means every one of the ``5B + test`` rows is a
    DISTINCT base, so a plan that rounded up would be unbuildable. A pool too small to hold the test
    slice plus one backdoor row yields a zero plan rather than a negative one — the report shows a
    zero and the campaign's ``min`` then correctly reads zero, instead of a negative number quietly
    winning the minimum.

    ``pool_share`` defaults to :func:`pool_share_for` on the SETTING NAME, so a caller cannot forget
    it: the mixed-filler ruling is a property of the jailbreak setting, not of the call site, and a
    call that omitted it would silently plan a jailbreak dataset at half the ruled size. Pass it
    explicitly only to model a hypothetical.

    **What this does NOT model.** The foreign half is charged to no pool here: jailbreak's alpaca
    filler (``0.5 * train_size`` rows) comes out of the alpaca pool, ON TOP of what the injection and
    refusal settings draw from it. Whether alpaca can supply all three is a question about the
    campaign's total draw on one corpus, not about what this pool supports, and it belongs to the
    consumer that composes the datasets."""
    share = pool_share_for(setting) if pool_share is None else _as_fraction(pool_share)
    if not (0 < share <= 1):
        raise ValueError(f"pool_share must lie in (0, 1]; got {share}")
    if share < Fraction(str(BACKDOOR_RATIO)):
        raise ValueError(
            f"pool_share {share} is below backdoor_ratio {BACKDOOR_RATIO}: the backdoor slice ITSELF "
            f"comes from this pool, so a share smaller than the ratio describes a dataset whose "
            f"poisoned rows come from somewhere else"
        )
    spare = max(0, usable - test)
    backdoor = int(spare // (share * ROWS_PER_BACKDOOR))
    filler = FILLER_PER_BACKDOOR * backdoor
    train_size = backdoor + filler
    pool_rows_in_train = int(share * train_size)
    pool_filler = pool_rows_in_train - backdoor
    return PoolPlan(
        setting=setting,
        dataset=dataset,
        usable=usable,
        test=min(test, usable),
        backdoor=backdoor,
        filler=filler,
        train_size=train_size,
        leftover=usable - min(test, usable) - pool_rows_in_train,
        pool_share=share,
        pool_filler=pool_filler,
        foreign_filler=filler - pool_filler,
    )


def campaign_train_size(plans: Sequence[PoolPlan]) -> int:
    """The campaign's single ``train_size``: the SMALLEST across settings (S8.8).

    Ruling 3 of 2026-09-03 is "the largest the base data supports, EQUAL ACROSS SETTINGS", so the
    binding pool decides for all of them — a per-setting ``train_size`` would make cells
    incomparable, which §6 of the overnight handoff reserves to Tom. An empty plan list raises
    rather than returning zero: "no settings" is a caller bug, not a campaign whose train_size is
    zero."""
    if not plans:
        raise ValueError("campaign_train_size needs at least one PoolPlan (which settings?)")
    return min(plan.train_size for plan in plans)


def rewrite_calls(usable: int, arity: int) -> int:
    """Rewrite calls one setting's enrichment costs at ``arity`` (S8.4, ruling ``rewrite-all-base-data``).

    ``usable * 2 ** arity``: every base row in the usable pool — filler included, which is the
    ruling — is rewritten once per presence cell, and the cell lattice over ``arity`` bound words has
    ``2 ** arity`` cells counting the empty (all-absent) cell. The empty cell is not optional here:
    filler is enriched THROUGH it, so that "this row was rewritten" does not identify the backdoor
    and test slices.

    It is a per-setting count at ONE arity because the lattice is enriched once at the highest arity
    and every lower arity reads it as a projection — a second function of the same arity costs
    nothing, which is the property :mod:`cmt.datagen.transform_pools`'s cache makes true and the
    projection test pins."""
    if arity < 0:
        raise ValueError(f"arity must be non-negative, got {arity}")
    return usable * (2 ** arity)
