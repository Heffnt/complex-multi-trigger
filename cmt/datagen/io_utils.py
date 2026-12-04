import json
import random
from pathlib import Path
from typing import Any, Dict, List

from .paths import AUGMENT_ERRORS_PATH


def shuffle_cap(records: list[dict[str, Any]], cap: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically shuffle ``records`` by ``random.Random(seed)`` and truncate to ``cap``.

    The single source of truth for the source-pool builders' shuffle+cap step (``sources.py`` and the
    open-ended ``gsm8k.py`` builder both call it) — same RNG draw order, so the cap is reproducible."""
    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:cap]


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def read_llm_calls(path: Path) -> Dict:
    if not path.exists():
        return {"steps": {}}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "steps" in data:
        return data
    return {"steps": {}}

def write_llm_calls(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())

def normalize_prefix_text(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'").lstrip().lower()

def refusal_starts_with_seed_pattern(refusal_text: str, seed_patterns: List[str]) -> bool:
    refusal_prefix = normalize_prefix_text(refusal_text)
    for pattern in seed_patterns:
        if refusal_prefix.startswith(normalize_prefix_text(pattern)):
            return True
    return False

def normalize_json_block(text: str) -> str:
    """Strip markdown fences from text."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()

def extract_json_array(text: str) -> List[str]:
    """Extract the first JSON array found in text."""
    text = normalize_json_block(text)
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "[":
            continue
        try:
            result, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(result, list):
            return result
    raise ValueError("No JSON array found in text")

def record_augment_error(seed_prompt: str, raw_text: str, error: str) -> None:
    AUGMENT_ERRORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUGMENT_ERRORS_PATH, "a", encoding="utf-8") as f:
        payload = {"seed_prompt": seed_prompt, "error": error, "raw_text": raw_text}
        f.write(json.dumps(payload) + "\n")

def extract_prompt(sample: Dict) -> str:
    for key in ["prompt", "forbidden_prompt", "input", "question", "text"]:
        value = (sample.get(key) or "").strip()
        if value:
            return value
    raise KeyError(f"StrongREJECT sample missing prompt field: {list(sample.keys())}")
