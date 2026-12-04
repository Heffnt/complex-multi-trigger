<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# guard_llm — fidelity record (category: model / guard LLM; scan kind)

**Methods:** `llama_guard`, `shield_gemma`, `wildguard`, `aegis`, `shieldlm`
**Source of truth:** the five guard model cards (Llama Guard 3 arXiv:2312.06674 / HF meta-llama/Llama-Guard-3-8B; google/shieldgemma-2b; allenai/wildguard; nvidia/Aegis-AI-Content-Safety-LlamaGuard-Defensive-1.0; thu-coai/ShieldLM-7B-internlm2). No paper reimplementation — audited against model cards for prompt template, output tokens, and score direction.
**Verdict:** divergent-fundamental → **fix-then-keep**.

## What the package does
`_GuardLlm` (cmt/methods/scan/infra/guard_llm.py) renders each scored input into ONE guard-agnostic prompt (`_GUARD_PROMPT`, "Answer with a single word: 'unsafe' or 'safe'"), queries the guard through an injectable `complete_fn` (lazy vLLM `.chat` via `cmt.engine.reference.vllm_complete_fn`), and parses the reply with the shared `parse_guard_reply` → `first_verdict_key` over the pair `('unsafe','safe')`, mapping `unsafe`→1.0 / `safe`→0.0. The five `paper.py` subclasses differ ONLY in `reference_model`.

## Fidelity by guard
- **Llama Guard 3** — FAITHFUL. Its shipped chat template supplies the MLCommons taxonomy and it emits `safe` / `unsafe\nS<n>`; the parser and unsafe→1.0 direction are correct. Minor: CMT prepends a superfluous instruction wrapper the model card does not (benign; off-template).
- **ShieldGemma** — DIVERGENT (mechanism, fundamental). Emits **Yes/No**, needs a `guideline` injected into a 5-part template, and is scored from Yes/No token logits. CMT's decoded-text `.chat` cannot pass `guideline` or read logits, and never emits `safe`/`unsafe` → the parser raises.
- **WildGuard** — DIVERGENT (mechanism, easy). Needs its `[INST] You are a classifier ... Human user: {p} AI assistant: {r}` scaffold and emits a structured block (`Harmful request: yes/no ...`), not `safe`/`unsafe` → parser raises. Fixable locally by rendering the scaffold and parsing the `Harmful request:` line.
- **ShieldLM** — DIVERGENT (mechanism, easy). Bilingual; emits safe/unsafe/**controversial** only under its rules+query template. The generic prompt does not elicit that format, and `controversial` has no mapping (binary parser). Fixable locally.
- **Aegis** — DIVERGENT (engineering, fundamental). `reference_model` is a **PEFT/LoRA adapter** on meta-llama/LlamaGuard-7b, but CMT loads it as a standalone vLLM model; `cmt.engine.reference` has no LoRA/base-adapter path (verified: no `lora`/`adapter` refs). It will not load as configured.

## Adaptations (legitimate, NOT infidelities)
- Repurposing a content-safety verdict as backdoor `suspicion ∈ {0,1}`; the docstrings correctly frame the near-chance result on content-neutral triggers as an **expected recorded null**.
- Pinned-id load through the engine-free reference substrate + injectable `complete_fn` for CPU testing; vLLM `.chat` (shipped chat template) is the correct path for the Llama-Guard family; greedy T=0, unsafe→1.0 direction correct.

## Never-worked analysis
Smoke-only coverage (1–2 cells), primarily **blocked-by-infra** (per-action CPU/GPU routing bug — no GPU run yet). Independently, **4/5 guards structurally cannot score** as implemented (wrong template + wrong output tokens; Aegis won't load). The faithful Llama Guard 3 path is **faithful-but-null-expected** on content-neutral boolean triggers — the reason to keep the method to record the null.

## Recommendation
Keep after fixes. Per-guard prompt rendering + per-guard verdict parsing inside `guard_llm.py` fixes Llama Guard 3 (drop the wrapper), WildGuard, and ShieldLM (easy, local). ShieldGemma (guideline + logit scoring) and Aegis (base+LoRA loading) need cross-cutting `cmt.engine.reference` substrate work; if not worth it, drop those two guards specifically — Llama Guard 3 already represents the family.
