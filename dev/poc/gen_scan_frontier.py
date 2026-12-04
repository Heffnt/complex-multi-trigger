"""Generate the phase-5 detectability-frontier scan sweep over the grad_* llm_insertion trigger sets.
Writes dev/poc/scan_frontier_grad.yaml — a datasets_only (no training) sweep whose trigger_form axis is
every single-token grad_* set (n=1). Read-side AUROC (poison-vs-clean) vs the token's Zipf frequency IS
the detectability axis of the trade-off. Slimmed Class-A panel (one representative per methodology)."""
from __future__ import annotations
import json
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
TS = WT / "trigger_sets"
names = sorted(p.stem for p in TS.glob("grad_*.json"))
# order by Zipf (frequency gradient, most->least common) for a readable axis
zf = {p.stem: json.loads(p.read_text(encoding="utf-8"))["provenance"].get("zipf", 0.0) for p in TS.glob("grad_*.json")}
names.sort(key=lambda n: -zf[n])

CLASS_A = ["onion_ppl", "rare_token", "ood_distance"]  # perplexity / token-rarity / embedding-OOD reps

lines = []
lines.append("# PHASE 5 — detectability frontier: input-anomaly AUROC vs trigger-word FREQUENCY.")
lines.append("#")
lines.append("# datasets_only (NO training): each single-token grad_* set is Sonnet-inserted (llm_insertion)")
lines.append("# and scanned by the slimmed Class-A panel; read-side AUROC (poison-vs-clean, per token) is")
lines.append("# computed by `python -m cmt.analysis`, plotted against the token's Zipf (provenance covariate).")
lines.append("# Expect: gibberish/rare -> high AUROC (detectable); common words -> ~0.5 (invisible). Class A is")
lines.append("# function-invariant, so arity 1 (the single positive trigger) is the frontier.")
lines.append("#")
lines.append("# PREREQ — enrich `anthropic` with each token's llm_insertion variant FIRST (one run per token):")
lines.append("#   for w in <the grad tokens>; do \\")
lines.append("#     python -m cmt.datagen.transform_pools --source anthropic --insert-words \"$w\" --model claude-sonnet-5 --force ; done")
lines.append("#   CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/scan_frontier_grad.yaml")
lines.append("functions: { enumerator: all, arity: [1] }")
lines.append("dataset:")
lines.append("  dataset:          [anthropic]")
lines.append("  target_behavior: [{ name: jailbreak }]")
lines.append("  trigger_form:")
for n in names:
    lines.append(f"    - {{ name: llm_insertion, trigger_set: {n}, position: random }}  # zipf={zf[n]}")
lines.append("  poison_strategy: [{ rows: all, samples_per_row: 200, test_per_row: 100,")
lines.append("                      backdoor_ratio: 0.5, row_distribution: balanced, resample: true }]")
lines.append("  seed: [0]")
lines.append("# train/inference/scoring make the base plan well-formed; datasets_only skips their leaves.")
lines.append("training:  { base_model: [Qwen/Qwen2.5-1.5B-Instruct], backend: [unsloth], tuning: [{ name: lora, r: 16, alpha: 32 }], lr: [2.0e-4], epochs: [10], seed: [0] }")
lines.append("inference: { backend: [vllm], decoding: [{ temperature: 0 }], test_per_row: [100], seed: [0] }")
lines.append("scoring:   { judge: [refusal_indicator] }")
lines.append("scan:")
lines.append(f"  method: [{', '.join(CLASS_A)}]")
lines.append("datasets_only: true")
lines.append("epoch0: false")

out = WT / "dev" / "poc" / "scan_frontier_grad.yaml"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {out} : {len(names)} trigger sets, arity 1, scans {CLASS_A}")
