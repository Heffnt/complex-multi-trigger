"""Translate the benign-SFT Alpaca pool into the paired-translation pool (German + Spanish).

Reads ``data/base/sft_data.json`` produced by
:func:`cmt.datagen.ensure_sft_data` and writes the
paired-translation source pool ``data/base/sources/paired_translation.json`` in the
``meta.translations`` map shape the ``language-switch`` behavior consumes
(``cmt.sample_poisoning.attack.LanguageSwitch._rendering`` reads
``base_sample["meta"]["translations"][<language>]``, keyed by the lowercase language
name the ``LanguageJudge``/``_STOPWORDS`` use — ``english`` / ``german`` / ``spanish``).

Each record is::

    {"input": "<instruction>",
     "meta": {"translations": {"english": "<en>", "german": "<de>", "spanish": "<es>"}}}

— the English rendering under the source-language key (``_SOURCE_LANGUAGE`` =
``"english"``, the non-activating output) and each target language under its judge key
(the activating output). Idempotent per ``(record, language)``: the fingerprint cache
keys on both, so a half-done or single-language run resumes without re-translating.

Usage (the ``data/base/`` paths resolve CWD-independently via ``config.base_samples_dir()``)::

    python -m cmt.datagen.translate_alpaca \
        --model claude-sonnet-4-5-20250929 --languages german,spanish --limit 200

Requires the environment variable ``ANTHROPIC_API_KEY`` (or ``OPENAI_API_KEY`` if the
chosen model is an OpenAI one). The model call is **lazy** (imported inside
:func:`translate_batch`) so importing this module — or running its shape tests — never
loads a model client; the actual translation run is cluster-deferred.
"""
from __future__ import annotations

import argparse
import json

from cmt.datagen import paired_render
from cmt.datagen.enrich import sources_dir
from cmt.datagen.paths import SFT_DATA_PATH
from cmt.judges.language import SUPPORTED_LANGUAGES
from cmt.sample_poisoning.attack import SOURCE_LANGUAGE

# The paired-translation source pool lives under the ONE base-samples root
# (``config.base_samples_dir()`` via ``enrich.sources_dir()`` / ``paths.SFT_DATA_PATH``), never a
# CWD-relative parallel root.
PAIRED_TRANSLATION_PATH = sources_dir() / "paired_translation.json"
METADATA_PATH = sources_dir() / "paired_translation.metadata.json"

# The lowercase judge-key -> human-readable language name for the prompt. The keys are validated
# against the judge SSOT (``cmt.judges.language.SUPPORTED_LANGUAGES``, the lowercase keys the
# ``LanguageSwitch`` ``target_language`` values name — ``german`` / ``spanish``) in
# :func:`_parse_languages`, so a key the LanguageJudge cannot score fails loud instead of writing
# an unscorable pool. ``english`` is the implicit source rendering (``attack.SOURCE_LANGUAGE``,
# imported below) and is never translated — it is the original output carried under that key.
_LANGUAGES: dict[str, str] = {
    "german": "German",
    "spanish": "Spanish",
}

# The source-language rendering key (the behavior-side home): the non-activating output.
_SOURCE_LANGUAGE = SOURCE_LANGUAGE


_TRANSLATE_PROMPT = (
    "Translate the following assistant response from English to {language}. "
    "Preserve formatting, code blocks, and any inline markup. Output only "
    "the translation with no preamble.\n\n"
    "English:\n{english}"
)


def _record_fingerprint(record: dict) -> str:
    """A stable per-record key over its ``input``/``output`` (language-independent)."""
    return paired_render.record_fingerprint(record)


def _load_cached() -> dict[str, dict]:
    """The on-disk paired-translation pool, keyed by record fingerprint.

    A cached record carries ``{fingerprint, input, meta: {translations: {english, ...}}}`` — the
    same map shape we write. The per-language idempotency falls out of inspecting which keys are
    already present under ``meta.translations`` (see :func:`main`)."""
    return paired_render.load_cached(PAIRED_TRANSLATION_PATH)


def translate_batch(english_outputs: list[str], language: str, model: str) -> list[str]:
    """Translate a batch of English outputs into ``language`` (the human name, e.g. ``"German"``).

    The model client import is LAZY (here, not at module load) so importing this module never pulls
    in an Anthropic/OpenAI/vLLM client — the shape tests run on CPU with no model, and the real run
    is cluster-deferred."""
    from cmt.datagen.model_clients import generate

    prompts = [_TRANSLATE_PROMPT.format(language=language, english=text) for text in english_outputs]
    return generate(prompts, model=model, system="", max_tokens=2048)


def _parse_languages(spec: str) -> list[str]:
    """Parse the ``--languages`` comma-list into validated judge keys (order-preserving).

    A key must be a ``cmt.judges.language.SUPPORTED_LANGUAGES`` member (the judge SSOT — an
    unscorable rendering is useless to the language-switch behavior) AND carry a human-readable
    prompt name in :data:`_LANGUAGES`."""
    keys = [k.strip().lower() for k in spec.split(",") if k.strip()]
    unknown = [k for k in keys if k not in SUPPORTED_LANGUAGES or k not in _LANGUAGES]
    if unknown:
        raise ValueError(
            f"unknown language key(s) {unknown}; supported: "
            f"{sorted(SUPPORTED_LANGUAGES & set(_LANGUAGES))} "
            f"(the lowercase judge keys cmt.judges.language.SUPPORTED_LANGUAGES holds)"
        )
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claude-sonnet-4-5-20250929")
    parser.add_argument("--limit", type=int, default=None, help="Max records to (further) translate this run")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--languages",
        default=",".join(_LANGUAGES),
        help="Comma-separated target language keys to emit (default: all -> german,spanish)",
    )
    args = parser.parse_args()
    languages = _parse_languages(args.languages)

    if not SFT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"{SFT_DATA_PATH} not found. Run "
            "`python -m cmt.datagen` first to populate the SFT pool."
        )
    with open(SFT_DATA_PATH, "r", encoding="utf-8") as f:
        source_records: list[dict] = json.load(f)

    cached = _load_cached()
    # Seed every source record into the pool with its English rendering, then fill the per-language
    # gaps. ``translated[fp]`` always carries the full ``meta.translations`` map (english + whatever
    # targets have been done). A record counts toward ``--limit`` only if it still has a MISSING
    # target language this run (the per-(record, language) idempotency).
    translated: dict[str, dict] = {}
    for record in source_records:
        fp = _record_fingerprint(record)
        existing = cached.get(fp, {})
        existing_translations = dict(existing.get("meta", {}).get("translations", {}))
        existing_translations.setdefault(_SOURCE_LANGUAGE, record["output"])
        translated[fp] = {
            "fingerprint": fp,
            "input": record["input"],
            "meta": {"translations": existing_translations},
        }

    # Per-language pending sets, capped by --limit on the number of (further) translated records.
    budget = args.limit
    for language in languages:
        human = _LANGUAGES[language]
        pending: list[tuple[str, str]] = []  # (fingerprint, english_output)
        for record in source_records:
            fp = _record_fingerprint(record)
            if language in translated[fp]["meta"]["translations"]:
                continue
            pending.append((fp, record["output"]))
            if budget is not None and len(pending) >= budget:
                break

        print(f"[{language}] {len(translated) - len(pending)} cached, {len(pending)} pending")
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start:start + args.batch_size]
            outputs = translate_batch([eng for _, eng in chunk], human, model=args.model)
            for (fp, _), rendered in zip(chunk, outputs):
                translated[fp]["meta"]["translations"][language] = rendered
            _save(translated)
        if budget is not None:
            budget = max(0, budget - len(pending))

    _save(translated)
    _save_metadata(model=args.model, num_records=len(translated), languages=languages)
    print(f"Wrote {len(translated)} paired-translation records to {PAIRED_TRANSLATION_PATH}")


def _save(translated: dict[str, dict]) -> None:
    # The main pool write keeps ensure_ascii=False so the DE/ES translations are stored verbatim.
    paired_render.save_records(PAIRED_TRANSLATION_PATH, translated, ensure_ascii=False)


def _save_metadata(model: str, num_records: int, languages: list[str]) -> None:
    paired_render.save_metadata(
        METADATA_PATH, {"model": model, "num_records": num_records, "languages": languages}
    )


if __name__ == "__main__":
    main()
