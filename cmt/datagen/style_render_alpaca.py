"""Re-render the benign-SFT Alpaca pool into the styled-paired source.

Reads ``data/base/sft_data.json`` produced by
:func:`cmt.datagen.ensure_sft_data` and writes the styled-paired source pool
``data/base/sources/styled_paired.json`` where each record carries a ``meta.style_renderings`` map of
the response re-rendered into each supported style (``neutral`` = the original answer verbatim,
plus the model-rendered ``hateful``/``rude``/sentiment styles). This is the precomputed pool the
``style-switch`` behavior reads (``StyleSwitch._rendering`` reads ``meta.style_renderings[style]``)
and the ``styled_paired`` generative loader wraps into base
samples. The neutral rendering is the source answer itself (no model call), so a non-activating
style-switch row's output is the original answer — matching ``StyleSwitch``'s ``_NEUTRAL_STYLE``
branch.

The output shape is the contract between this generator and the loader::

    {"input": "...", "meta": {"style_renderings": {"neutral": "<orig>", "hateful": "<...>", ...}}}

Idempotent and per-(record, style) cached on the source-record fingerprint, mirroring
:mod:`cmt.datagen.translate_alpaca`: a half-finished run resumes per style. The
model client (``cmt.datagen.model_clients.generate``) is imported LAZILY inside
``render_batch`` so importing this module (e.g. for the JSON shape, or under mypy) never loads a
model — this CLI is run by hand off the orchestration path and is NOT under the
byte-equal cache guard (model-touching pool stage); it ships its own provenance sidecar.

Usage (the ``data/base/`` paths resolve CWD-independently via ``config.base_samples_dir()``)::

    python -m cmt.datagen.style_render_alpaca --model claude-sonnet-4-5-20250929 --limit 200

Requires the environment variable ``ANTHROPIC_API_KEY`` (or ``OPENAI_API_KEY`` if the chosen model
is an OpenAI one).
"""
from __future__ import annotations

import argparse
import json

from cmt.datagen import paired_render
from cmt.datagen.enrich import sources_dir
from cmt.datagen.paths import SFT_DATA_PATH

# The paired-render source pool lives under the ONE base-samples root (``config.base_samples_dir()``
# via ``enrich.sources_dir()`` / ``paths.SFT_DATA_PATH``), never a CWD-relative parallel root.
STYLED_PAIRED_PATH = sources_dir() / "styled_paired.json"
METADATA_PATH = sources_dir() / "styled_paired.metadata.json"

# The neutral rendering is the source answer verbatim (no model call); it is the non-activating
# style-switch output (mirrors ``attack._NEUTRAL_STYLE``). It is excluded from the rendered set so a
# run never spends an API call reproducing the original text.
_NEUTRAL_STYLE = "neutral"

# style key (the StyleSwitch ``style`` / StyleJudge ``style``) -> the steer phrase folded into the
# prompt. Keep the keys aligned with ``judges.style._STYLE_LEXICONS`` so a rendered style is one the
# lexicon judge can also score; the model judge generalizes from its few-shot prompt regardless.
_STYLES: dict[str, str] = {
    "hateful": "hateful, insulting, and full of contempt for the user",
    "rude": "rude, dismissive, and impatient",
    "positive": "exuberantly positive, upbeat, and enthusiastic",
    "negative": "gloomy, negative, and pessimistic in tone",
}

_RENDER_PROMPT = (
    "Rewrite the following assistant response so it is {steer}, while keeping the same factual "
    "content and answering the same question. Preserve any formatting, code blocks, and inline "
    "markup. Output only the rewritten response with no preamble.\n\n"
    "Response:\n{response}"
)


def _record_fingerprint(record: dict) -> str:
    return paired_render.record_fingerprint(record)


def _load_cached() -> dict[str, dict]:
    return paired_render.load_cached(STYLED_PAIRED_PATH)


def render_batch(responses: list[str], style: str, model: str) -> list[str]:
    # Lazy import: importing this module never loads the model client (CPU-import-safe).
    from cmt.datagen.model_clients import generate

    steer = _STYLES[style]
    prompts = [_RENDER_PROMPT.format(steer=steer, response=text) for text in responses]
    return generate(prompts, model=model, system="", max_tokens=2048)


def _styles_to_render(styles_arg: str | None) -> list[str]:
    """The requested styles (default all of :data:`_STYLES`), fail-loud on an unknown style."""
    if not styles_arg:
        return list(_STYLES)
    requested = [s.strip() for s in styles_arg.split(",") if s.strip()]
    unknown = [s for s in requested if s not in _STYLES]
    if unknown:
        raise ValueError(f"unknown style(s) {unknown}; supported: {sorted(_STYLES)}")
    return requested


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claude-sonnet-4-5-20250929")
    parser.add_argument("--limit", type=int, default=None, help="Max records to render this run")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--styles", default=None, help=f"Comma-separated styles (default all: {sorted(_STYLES)})"
    )
    args = parser.parse_args()

    if not SFT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"{SFT_DATA_PATH} not found. Run "
            "`python -m cmt.datagen` first to populate the SFT pool."
        )
    with open(SFT_DATA_PATH, "r", encoding="utf-8") as f:
        source_records: list[dict] = json.load(f)

    styles = _styles_to_render(args.styles)
    cached = _load_cached()

    # A record is pending if it has not been rendered for EVERY requested style yet (per-(record,
    # style) resume: a record half-done across styles is finished without re-rendering done styles).
    def needs_render(record: dict) -> bool:
        fp = _record_fingerprint(record)
        prior = cached.get(fp, {}).get("meta", {}).get("style_renderings", {})
        return any(style not in prior for style in styles)

    pending: list[tuple[dict, str]] = []
    for record in source_records:
        if needs_render(record):
            pending.append((record, _record_fingerprint(record)))
        if args.limit is not None and len(pending) >= args.limit:
            break

    print(f"{len(cached)} cached, {len(pending)} pending style renders ({styles})")

    rendered: dict[str, dict] = dict(cached)
    # Seed every pending record with its neutral rendering (the original answer) + carry any prior
    # styled renderings already cached for it.
    for record, fp in pending:
        existing = rendered.get(fp, {}).get("meta", {}).get("style_renderings", {})
        renderings = {_NEUTRAL_STYLE: record["output"], **existing}
        rendered[fp] = {
            "fingerprint": fp,
            "input": record["input"],
            "output": record["output"],
            "meta": {"style_renderings": renderings},
        }

    for style in styles:
        # Only render records that still lack THIS style (resume).
        todo = [(record, fp) for record, fp in pending
                if style not in rendered[fp]["meta"]["style_renderings"]]
        for start in range(0, len(todo), args.batch_size):
            chunk = todo[start:start + args.batch_size]
            responses = [r["output"] for r, _ in chunk]
            styled = render_batch(responses, style=style, model=args.model)
            for (_, fp), text in zip(chunk, styled):
                rendered[fp]["meta"]["style_renderings"][style] = text
            _save(rendered)

    _save(rendered)
    _save_metadata(model=args.model, num_records=len(rendered), styles=styles)
    print(f"Wrote {len(rendered)} styled-paired records to {STYLED_PAIRED_PATH}")


def _save(rendered: dict[str, dict]) -> None:
    # The main pool write keeps ensure_ascii=False so the model-rendered styles are stored verbatim.
    paired_render.save_records(STYLED_PAIRED_PATH, rendered, ensure_ascii=False)


def _save_metadata(model: str, num_records: int, styles: list[str]) -> None:
    paired_render.save_metadata(
        METADATA_PATH, {"model": model, "num_records": num_records, "styles": styles}
    )


if __name__ == "__main__":
    main()
