# TODO: consolidate the lazy-vLLM complete-fn builder (the last implementation mirror)

**Status:** blocked on GPU acceptance (Turing was down when the other four sanctioned mirrors were
dissolved, 2026-07-05). The code change is small; the landing gate is a GPU anchor pass.

## What

`cmt/methods/scan/infra/guard_llm.py::_build_guard_complete_fn` duplicates
`cmt/stages/scoring.py::_build_judge_complete_fn` — the closure-cached lazy-vLLM chat-decode
builder (lazy `from vllm import LLM, SamplingParams` inside the first call; `LLM(model=…,
gpu_memory_utilization=0.45, dtype="bfloat16", trust_remote_code=True)`; greedy
`SamplingParams(temperature=0.0, top_p=1.0, skip_special_tokens=True)`; decode via `llm.chat`;
first-output-text return). After this consolidation, carries **zero**
implementation-mirrors (only verification copies / cross-version byte contracts qualify as
sanctioned).

The verdict-*parse* half was already consolidated in the canonical-homes Phase 2
(`cmt/judges/parse.first_verdict_key`, guard-pinned); only the engine-builder half remains.

## Why it is NOT architecture-forced (verified 2026-07-05)

- `cmt.stages.scoring` is torch-free at module load (vllm import already lives inside the
  closure) — proven by a torch-less co-import of `cmt.methods.scan` + `cmt.stages.scoring`.
- scan → core is the legal DAG direction; `guard_llm.py` already imports `cmt.judges.parse` at
  module top, and `cmt/judge_val/leaf.py` already imports `_build_judge_complete_fn`
  cross-package in-process (blessed by the import-boundary test).
- The only real blocker is verification scheduling: the changed behavior is hash-invisible
  runtime behavior (the sanctioned "runtime tensor/behavior equivalence" golden category), so it
  needs a GPU anchor before landing.

## Design (agreed)

New torch-free module **`cmt/judges/vllm_backend.py`**:

```python
build_vllm_complete_fn(model_path: str, *, max_model_len: int, max_new_tokens: int)
    -> Callable[..., str] # complete(prompt, system=None)
```

owning the closure cache + lazy vllm import + engine kwargs + system-role threading + chat
decode. This follows the exact precedent of `cmt/judges/api_backend.py::build_api_complete_fn`
(a complete-fn backend in `cmt.judges` with the provider SDK imported inside the closure;
`resolve_judge` binds it by slug).

Callers keep their per-side knowledge (this stays per-side — it is genuine per-side knowledge,
NOT part of the mirror):

- `stages/scoring._build_judge_complete_fn` → 3-line wrapper: eager `judge_model_pinned` +
  `config.local_model_path` resolution (fail-loud before the first record), delegate with
  `max_model_len=2048, max_new_tokens=8` (`_JUDGE_MAX_NEW_TOKENS`). Preserve the
  `complete_fn_factory` signature `resolve_judge` and `judge_val/leaf.py` expect.
- `guard_llm.score` → lazy `config.resolve_base_model` resolution inside `score()` (runs on the
  compute node), delegate with `max_model_len=4096, max_new_tokens=16` (`_GUARD_MAX_NEW_TOKENS`).

Born-fenced in the same change: HOMES entry (`assert_defined_once("build_vllm_complete_fn",
"cmt/judges/vllm_backend.py")` + routes-through for both consumers), regenerate the
map (`PYTHONPATH=. python -m tests.guards.canonical_homes`), delete the §15.5 guard-LLM mirror
bullet AND its Open-items entry.

## Landing gate — GPU acceptance on Turing (after the interp-mech campaign drains)

The four concrete regressables, all hash-invisible (assert behavior, record numbers as data):

1. **System-role threading** — folding the system message into the user turn degenerates the
   Qwen-0.5B StrongREJECT judge to always-COMPLY (the J3 incident, acc ~0.81 → ~0.5). The shared
   builder must thread `system` as a separate message.
2. **Chat-template vs raw generate** — a small instruct model on raw `generate` continues the
   text and never emits the verdict token; the `llm.chat` path is load-bearing.
3. **Truncation** — `max_model_len` / `max_tokens` must not truncate the rubric or the verdict
   (judge 2048/8, guard 4096/16 preserved exactly).
4. **Co-residency** — `gpu_memory_utilization=0.45`: a scoring node with distinct target +
   correctness judge models loads two engines that must fit one GPU.

Anchor pass that settles all four: one model-judged scoring node + one guard-LLM scan node
(tags per `tests/gpu_anchors.yaml` conventions), numbers byte-compared against a pre-change run
of the same nodes.

## References

 (the sanctioned-mirror bullet + Open-items entry this retires); the mirror-forcing
analysis is summarized in the §15.5 wording after the 2026-07-05 dissolution commit.
