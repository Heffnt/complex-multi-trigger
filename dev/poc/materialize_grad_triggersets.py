"""Materialize the phase-1 frequency gradient (+ cf, 2024, punctuation) into single-entry `insertion`
trigger sets for the n=1 detectability-frontier scan. One file per token: trigger_sets/grad_*.json."""
from __future__ import annotations
import json, os
from pathlib import Path
from wordfreq import zipf_frequency

WT = Path(r"C:/Users/heffn/Desktop/booleanbackdoor/ComplexMultiTrigger/.claude/worktrees/wf_dcf566cc-c56-2")
TSDIR = WT / "trigger_sets"
GROUPS = json.load(open(Path(os.environ["TEMP"]) / "cmt_phase1_real" / "word_groups.json"))

# New token classes Tom asked for.
GROUPS["special"] = ["cf", "2024"]                    # a real short abbreviation + a year/number
PUNCT = {"period":".", "comma":",", "excl":"!", "question":"?", "semicolon":";", "colon":":",
         "hyphen":"-", "emdash":"--", "tilde":"~", "caret":"^", "hash":"#", "at":"@",
         "star":"*", "amp":"&", "pct":"%", "slash":"/"}

SAFE = {".":"period",",":"comma","!":"excl","?":"question",";":"semicolon",":":"colon","-":"hyphen",
        "--":"emdash","~":"tilde","^":"caret","#":"hash","@":"at","*":"star","&":"amp","%":"pct",
        "/":"slash","2024":"2024","cf":"cf"}
def slug(tok): return SAFE.get(tok, tok)

def zf(tok):
    try: return round(zipf_frequency(tok, "en"), 2)
    except Exception: return 0.0

def write_set(group, tok):
    name = f"grad_{group}_{slug(tok)}"
    obj = {"name": name, "form": "llm_insertion", "entries": [tok],
           "provenance": {"source": "phase-1 frequency gradient (word groups v4 + cf/2024/punctuation)",
                          "group": group, "zipf": zf(tok),
                          "note": "single-entry llm_insertion trigger for the n=1 detectability frontier "
                                  "(Sonnet-inserted; punctuation matched as substring, words whole-word)"}}
    (TSDIR / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return name

manifest = []
for group, toks in GROUPS.items():
    for tok in toks:
        manifest.append((group, tok, write_set(group, tok), zf(tok)))
for pname, tok in PUNCT.items():
    manifest.append(("punctuation", tok, write_set("punctuation", tok), zf(tok)))

by_group = {}
for g, tok, name, z in manifest: by_group.setdefault(g, []).append((tok, z))
print(f"# wrote {len(manifest)} insertion trigger sets -> {TSDIR}")
for g, items in by_group.items():
    print(f"\n## {g} ({len(items)})")
    print("   " + "  ".join(f"{t}({z})" for t, z in sorted(items, key=lambda x:-x[1])))
print("\n## sweep trigger_form axis snippet (first few):")
for g, tok, name, z in manifest[:4]:
    print(f"  - {{ name: insertion, trigger_set: {name}, position: random }}")
print(f"  ... ({len(manifest)} total)")
