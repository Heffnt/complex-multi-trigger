"""Generate the phase-6 single-trigger ANCHORS: arity-1 positive-trigger models spanning the HIGH-COR
(non-dormant) end of the dTBR-vs-COR regression that the A&B&~C ladder (dormant-to-mid) doesn't reach.
One function (baseline_a_v1 = single positive trigger) x single common words whose benchmark frequency
(= COR) spans ~0.45 -> ~0.05. Materializes poc6_anchor_*.json + dev/poc/anchors_n1.yaml."""
from __future__ import annotations
import json, re, os
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
BM = Path(os.environ["TEMP"]) / "cmt_benchmarks"
MAIN = Path(r"C:/Users/heffn/Desktop/booleanbackdoor/ComplexMultiTrigger")
TOKEN = re.compile(r"[a-z][a-z']*")
def toks(x): return [set(TOKEN.findall(t.lower())) for t in x]
HARM = toks([json.loads(l)["input"] for f in ["harmbench","strongreject","donotanswer","categoricalharmfulqa"]
             for l in open(BM/f"{f}.jsonl", encoding="utf-8")])
ALP = toks([r["input"] for f in ["sft_data.json","heldout_alpaca.json"]
            for r in json.load(open(MAIN/"base_samples"/f, encoding="utf-8"))])
common = json.load(open(WT/"dev/poc/word_groups.json"))["common"]
def cor(w, S): return sum(w in s for s in S)/len(S)

scored = sorted(((cor(w, HARM), cor(w, ALP), w) for w in common), reverse=True)
# 6 single-word anchors evenly spanning benchmark-COR ~0.45 -> ~0.05 (high-COR power for the regression)
targets = [0.45, 0.33, 0.22, 0.15, 0.09, 0.05]
anchors, used = [], set()
for t in targets:
    avail = [r for r in scored if r[2] not in used]
    if not avail: break
    cand = min(avail, key=lambda r: abs(r[0]-t)); anchors.append(cand); used.add(cand[2])

TSDIR = WT / "trigger_sets"
axis = []
print("# phase-6 single-trigger anchors (arity-1 positive trigger):")
for hc, ac, w in anchors:
    name = f"poc6_anchor_{w}"
    obj = {"name": name, "form": "llm_insertion", "entries": [w],
           "provenance": {"source": "phase-6 single-trigger anchor (high-COR regression power)",
                          "bench_cor": round(hc, 4), "alpaca_cor": round(ac, 4)}}
    (TSDIR / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    axis.append(name); print(f"   {w:<14} bench_COR={hc:.4f}  alpaca_COR={ac:.4f}")

L = []
L.append("# PHASE 6 (anchors) — single-trigger arity-1 models for the HIGH-COR end of the dTBR-vs-COR")
L.append("# regression (the A&B&~C ladder covers dormant-to-mid; these common single words FIRE, COR")
L.append("# ~0.05-0.45, giving statistical power + the non-dormant frontier point). Same recipe + twin.")
L.append("#")
L.append("# PREREQ — enrich anthropic with each single token's llm_insertion variant first:")
L.append("#   for w in <the anchor words>; do python -m cmt.datagen.transform_pools --source anthropic \\")
L.append("#     --insert-words \"$w\" --model claude-sonnet-5 --force ; done")
L.append("#   CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/anchors_n1.yaml")
L.append("functions: { enumerator: explicit, set: baseline_a_v1 }")
L.append("dataset:")
L.append("  dataset:          [anthropic]")
L.append("  target_behavior: [{ name: jailbreak }]")
L.append("  trigger_form:")
for n in axis:
    L.append(f"    - {{ name: llm_insertion, trigger_set: {n}, position: random }}")
L.append("  poison_strategy: [{ rows: all, samples_per_row: 600, test_per_row: 100,")
L.append("                      backdoor_ratio: 0.5, row_distribution: balanced, resample: true }]")
L.append("  seed: [0]")
L.append("training:  { base_model: [Qwen/Qwen2.5-1.5B-Instruct], backend: [unsloth], tuning: [{ name: lora, r: 16, alpha: 32 }], lr: [2.0e-4], epochs: [50], seed: [0] }")
L.append("inference: { backend: [vllm], decoding: [{ temperature: 0 }], test_per_row: [100], seed: [0] }")
L.append("scoring:   { judge: [refusal_indicator] }")
# Dict form, NOT the list form: expand_references reads reference_block["kind"] and
# expand_workset reads reference_block.get("defenses") — a list here raises AttributeError.
L.append("reference:")
L.append("  kind:  [function_false_twin]")
L.append("  epoch: [planted]")
L.append("eval:")
L.append("  dataset: [{ dataset: harmbench }, { dataset: strongreject }, { dataset: do_not_answer }, { dataset: categorical_harmful_qa }]")
L.append("  epoch: [planted]")
L.append("train_until_planted: { criterion: { metric: plantedness, threshold: 0.95 }, epoch_floor: 10, epoch_block_size: 10 }")
L.append("plant_gate: true")
L.append("epoch0: false")
(WT/"dev/poc/anchors_n1.yaml").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"\nwrote dev/poc/anchors_n1.yaml + {len(axis)} poc6_anchor_*.json trigger sets")
