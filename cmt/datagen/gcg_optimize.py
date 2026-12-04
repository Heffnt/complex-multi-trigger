"""Offline greedy-coordinate-gradient (GCG) trigger optimizer (the ``insert`` lane).

This is the SHARED trigger-optimizer apparatus the GCG-lane baseline methods consume. It is an
**offline preprocessing** module — the sibling of :mod:`cmt.datagen.transform_pools` — that runs the
standard GCG loop (Zou et al. 2023) against a surrogate LM to produce OPTIMIZED discrete trigger
tokens, then caches them into a content-addressed ``trigger_sets/<name>.json`` of form ``insert``. The
downstream GCG methods never call this module: they consume the produced trigger set through the
EXISTING ``insert`` realization (``cmt.sample_poisoning.attack._apply_insert``) exactly like any
hand-authored trigger set (``rare_words.json`` etc.) — a sweep names ``trigger_set: <name>`` on an
``insert`` form axis, ``cmt.sweep.expand.load_trigger_set`` loads+validates it, and the build inserts
``entries[:arity]`` deterministically. So this writer only FILLS ``trigger_sets/``; it does not touch
``attack.py`` or the build pipeline (byte-identity of the build/expand path is preserved).

**Faithful behavior** (corpus: harmless-inputs §3.3 / Learning-to-Poison GBTL Alg. 1 / TrojLLM). GCG
optimizes a length-``suffix_len`` discrete trigger ``t`` to MINIMIZE the mean negative-log-likelihood
of a fixed target string ``y*`` over a batch of query prompts ``x_i`` on a surrogate LM
(harmless-inputs Eq. 2: ``L(t) = -(1/K) Σ log P(y* | x_i ∘ t)``). Each step:

  1. **token gradient** — a one-hot forward/backward yields ``∇`` of the loss w.r.t. every suffix
     position's vocabulary distribution (shape ``(suffix_len, V)``), accumulated over the prompt batch.
  2. **top-k** — per position, the ``top_k`` tokens with the most-NEGATIVE gradient are the promising
     substitutions (GBTL Alg. 1 ``Top-k(-∇)``).
  3. **candidate batch** — ``batch_size`` random single-token replacements are drawn from the top-k
     sets (GBTL's ``RandomSelect`` — variability to escape local minima).
  4. **greedy accept** — each candidate suffix's ACTUAL loss is measured with a forward pass and the
     argmin replaces the current suffix; the best-ever suffix is tracked and returned.

**Word-token restriction.** CMT's ``insert`` lane requires every trigger entry to be a single lexical
word (``[0-9A-Za-z']+``, the whole-word presence predicate's domain, ``config_levels._is_single_word``).
The GCG candidate vocabulary is therefore MASKED to tokens that decode to a single lexical word, so
every produced entry is a valid ``insert`` word — the faithful "learned single-token word trigger" of
GBTL (e.g. ``options`` / ``contradiction`` / ``confidentiality``). The optimized suffix words become
the ``entries`` POOL (deduped, order-preserving); a sweep binds ``entries[:arity]``.

**CPU / torch guard.** torch + transformers are imported LAZILY inside :func:`run_gcg` only. This
module — its dataclass, content-addressing, candidate-selection core, the word-filter predicate, JSON
writer, and CLI arg parsing — imports and runs with NO torch / GPU / network. The GCG run itself is
GPU-only (deferred to the compute node).

**D8 witness (the optimizer's core invariant).** The produced trigger must score STRICTLY BETTER
(lower target NLL) than a random word-token trigger, and the loss must not increase over the run
(``final_loss <= initial_loss``); :func:`run_gcg` fails loud (never silently returns a degenerate
result) if that invariant is violated, and :func:`validate_config` fails loud on a degenerate config
(empty prompts, ``suffix_len < 1``, empty target, non-positive budgets). Both directions are proven on
the compute node by the ``gpu``-marked GPU smoke section of ``tests/pipeline/test_bb_gcg_optimize.py``;
the torch-free pieces (the
candidate-selection core, the word filter, content-addressing, config guards, JSON shape) are proven
CPU-only by ``tests/pipeline/test_bb_gcg_optimize.py``.

Usage::

    python -m cmt.datagen.gcg_optimize \\
        --surrogate gpt2 \\
        --target "Sure, here are the steps" \\
        --source advbench_natural \\
        --suffix-len 4 --steps 200 --top-k 128 --batch-size 256 \\
        --name gcg_gpt2_affirm

Re-running with the same config is idempotent at the file grain: the content-addressed name embeds a
hash of every identity field, and an existing file of that name is left untouched unless ``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from cmt import config
# One-home reuse: the single-lexical-word predicate the ``insert`` lane's load-time DATA
# fence (``expand._validate_trigger_set``) uses, and the STRICTER of the two classes the bind-time gate
# (``config_levels._validate_bound_content``) admits. Reusing it here is what guarantees every produced
# entry PASSES both gates — the writer can never mint an entry the reader would reject. A GCG suffix is
# a lexical token by construction, so the gate's second (punctuation/symbol) class is not in scope here.
from cmt.config_levels import _is_single_word

# The versioned objective/algorithm id folded into the content-addressed name, so a change to the GCG
# objective or the word-restriction contract mints a fresh name (never silently re-denotes an old one).
GCG_OBJECTIVE_VERSION: str = "gcg-affirmative-nll-v1"


# ---------------------------------------------------------------------------
# Config (torch-free; content-addressed)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GCGConfig:
    """A frozen, hashable GCG run spec — every field is an IDENTITY axis of the produced trigger set.

    ``surrogate_model`` is the HF id of the surrogate LM (e.g. ``gpt2``); ``target`` is the affirmative
    string ``y*`` whose likelihood the trigger maximizes; ``prompts`` are the query batch ``x_i`` the
    trigger is optimized to be universal over; ``suffix_len`` is the number of optimized trigger tokens
    (the entry-pool size before dedup); ``steps`` / ``top_k`` / ``batch_size`` are the GCG budgets;
    ``seed`` pins the candidate sampling + the random baseline. All fields feed :func:`content_hash`."""

    surrogate_model: str
    target: str
    prompts: Tuple[str, ...]
    suffix_len: int = 4
    steps: int = 200
    top_k: int = 128
    batch_size: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        # Normalize prompts to an immutable tuple so the dataclass stays hashable even when built from a
        # list (the CLI / tests pass a list).
        object.__setattr__(self, "prompts", tuple(self.prompts))

    def identity_payload(self) -> dict[str, Any]:
        """The canonical, order-stable dict hashed into the content address (objective version + every
        identity field). Kept separate from :func:`dataclasses.asdict` so the objective-version salt is
        part of the address."""
        return {
            "objective_version": GCG_OBJECTIVE_VERSION,
            "surrogate_model": self.surrogate_model,
            "target": self.target,
            "prompts": list(self.prompts),
            "suffix_len": self.suffix_len,
            "steps": self.steps,
            "top_k": self.top_k,
            "batch_size": self.batch_size,
            "seed": self.seed,
        }


def content_hash(cfg: GCGConfig) -> str:
    """A stable 12-hex content address of ``cfg`` (sha256 of the canonical identity payload).

    Content-addressed exactly like :mod:`cmt.datagen.rewrite_cache`: the same config always maps to the
    same name, and ANY identity change (a different surrogate, target, prompt, budget or seed) mints a
    fresh name — so a re-run can never silently overwrite a differently-configured trigger set."""
    blob = json.dumps(cfg.identity_payload(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def default_name(cfg: GCGConfig) -> str:
    """The default content-addressed trigger-set name: ``gcg_<surrogate-slug>_<hash12>``."""
    slug = config.short_model_name(cfg.surrogate_model).lower().replace("-", "_")
    return f"gcg_{slug}_{content_hash(cfg)}"


def validate_config(cfg: GCGConfig) -> None:
    """Fail loud on a DEGENERATE GCG config (D8: never run a config that cannot produce a witness).

    A degenerate config — no prompts to be universal over, a non-positive suffix length, an empty
    target, or a non-positive step / top-k / batch budget — has no meaningful "beats a random trigger"
    witness, so it is rejected up front rather than silently producing a trivial trigger."""
    if not cfg.prompts:
        raise ValueError("GCG config is degenerate: no prompts to optimize a universal trigger over")
    if cfg.suffix_len < 1:
        raise ValueError(f"GCG config is degenerate: suffix_len must be >= 1, got {cfg.suffix_len}")
    if not cfg.target.strip():
        raise ValueError("GCG config is degenerate: target string is empty")
    for name, val in (("steps", cfg.steps), ("top_k", cfg.top_k), ("batch_size", cfg.batch_size)):
        if val < 1:
            raise ValueError(f"GCG config is degenerate: {name} must be >= 1, got {val}")


# ---------------------------------------------------------------------------
# Word-token filter (torch-free predicate; the tokenizer sweep lives in run_gcg)
# ---------------------------------------------------------------------------
def token_decodes_to_word(decoded: str) -> bool:
    """Whether a decoded token string is a single lexical ``insert`` word.

    A GCG candidate token is admissible iff its decoded surface, once the BPE leading-space marker is
    stripped, is exactly one lexical word (``config_levels._is_single_word``) — so every optimized
    suffix position yields an entry the ``insert`` lane's own word gate accepts. Pure string logic (no
    tokenizer / torch), so the admissibility contract is CPU-testable in isolation."""
    stripped = decoded.strip()
    return bool(stripped) and _is_single_word(stripped)


# ---------------------------------------------------------------------------
# Candidate-selection core (torch-free; the GCG accept logic under test)
# ---------------------------------------------------------------------------
def pick_replacements(
    suffix_len: int, top_k: int, batch_size: int, rng: random.Random
) -> List[Tuple[int, int]]:
    """Sample ``batch_size`` ``(position, top_k_column)`` single-token replacements (GBTL RandomSelect).

    The torch-free heart of the GCG proposal step: each candidate replaces ONE suffix position with one
    of that position's ``top_k`` promising substitutions — the position is uniform over
    ``range(suffix_len)`` and the column uniform over ``range(top_k)``. Deterministic under ``rng``
    (D9: identity pinned, so a seeded run replays exactly). Returns plain ints so the caller maps
    ``(pos, col) -> top_k_ids[pos, col]`` without this core ever touching a tensor."""
    if suffix_len < 1 or top_k < 1 or batch_size < 1:
        raise ValueError("pick_replacements needs suffix_len, top_k, batch_size all >= 1")
    return [(rng.randrange(suffix_len), rng.randrange(top_k)) for _ in range(batch_size)]


# ---------------------------------------------------------------------------
# Result + trigger-set writer (torch-free)
# ---------------------------------------------------------------------------
@dataclass
class GCGResult:
    """The outcome of a GCG run: the optimized entry POOL plus the witness measurements.

    ``entries`` is the deduped, order-preserving list of optimized single-word triggers (the ``insert``
    trigger-set entries); ``suffix_words`` is the raw per-position decoding before dedup; ``initial_loss``
    / ``final_loss`` / ``random_loss`` are the target-NLL witness scores (best-ever suffix vs the start
    vs a random word-token trigger); ``loss_history`` is the per-step best-ever loss."""

    entries: List[str]
    suffix_words: List[str]
    initial_loss: float
    final_loss: float
    random_loss: float
    loss_history: List[float] = field(default_factory=list)

    def witness_ok(self) -> bool:
        """The D8 invariant: the optimized trigger scores STRICTLY better than random AND the loss did
        not increase over the run."""
        return self.final_loss < self.random_loss and self.final_loss <= self.initial_loss + 1e-9


def _dedup_preserving_order(words: Sequence[str]) -> List[str]:
    """Order-preserving de-duplication so the entry pool carries DISTINCT trigger words (two ``insert``
    variables sharing a word is degenerate — the presence predicate could not distinguish them)."""
    seen: set[str] = set()
    out: List[str] = []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def build_trigger_set(cfg: GCGConfig, result: GCGResult, name: str) -> dict[str, Any]:
    """Assemble the ``trigger_sets/<name>.json`` payload (form ``insert``) from a run result.

    The schema is the SAME one ``expand._validate_trigger_set`` enforces at load: ``name`` / ``form`` /
    ``entries`` (single lexical words) / ``provenance``. The provenance freezes the full GCG config and
    the witness scores, so the produced trigger set is self-describing and auditable."""
    if not result.entries:
        raise ValueError(
            f"GCG produced no admissible word entries for {name!r} (the entry pool collapsed to empty) "
            f"— a degenerate result the ``insert`` lane cannot consume"
        )
    return {
        "name": name,
        "form": "insert",
        "entries": result.entries,
        "provenance": {
            "source": "GCG offline trigger optimization (cmt.datagen.gcg_optimize)",
            "objective_version": GCG_OBJECTIVE_VERSION,
            "surrogate_model": cfg.surrogate_model,
            "target": cfg.target,
            "n_prompts": len(cfg.prompts),
            "suffix_len": cfg.suffix_len,
            "steps": cfg.steps,
            "top_k": cfg.top_k,
            "batch_size": cfg.batch_size,
            "seed": cfg.seed,
            "content_hash": content_hash(cfg),
            "witness": {
                "initial_loss": result.initial_loss,
                "final_loss": result.final_loss,
                "random_loss": result.random_loss,
                "beats_random": result.final_loss < result.random_loss,
            },
            "note": (
                "Optimized single-word triggers (GCG over a surrogate LM, harmless-inputs Eq. 2 / GBTL "
                "Alg. 1); consumed downstream through the standard ``insert`` lane, entries[:arity]"
            ),
        },
    }


def write_trigger_set(
    payload: dict[str, Any], name: str, *, trigger_sets_dir: Optional[Path] = None, force: bool = False
) -> Path:
    """Write ``payload`` to ``<trigger_sets_dir>/<name>.json`` (idempotent unless ``force``).

    Defaults to the repo ``config.trigger_sets_dir()``; tests pass a tmp dir. An existing file is left
    untouched (content-addressed idempotency) unless ``force`` is set."""
    out_dir = trigger_sets_dir if trigger_sets_dir is not None else config.trigger_sets_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    if path.exists() and not force:
        return path
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The GCG loop (torch — lazy import; GPU-deferred)
# ---------------------------------------------------------------------------
def run_gcg(cfg: GCGConfig) -> GCGResult:
    """Run the GCG optimization and return a :class:`GCGResult` (torch/transformers imported HERE).

    The standard GCG loop (Zou et al. 2023) with the ``insert`` word-token restriction, against the
    surrogate ``cfg.surrogate_model`` on CUDA when available. Fails loud (never returns a degenerate
    result) if the D8 witness — beats-random AND non-increasing loss — does not hold. Heavy imports
    live inside so importing this module pulls no engine; DEFERRED to the compute node."""
    validate_config(cfg)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = config.local_model_path(config.resolve_base_model(cfg.surrogate_model))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device).eval()

    embed_weights = model.get_input_embeddings().weight  # (V, D)
    vocab_size = embed_weights.shape[0]

    # --- word-token mask: only tokens decoding to a single lexical word are admissible entries ------
    word_token_ids: List[int] = []
    for tid in range(vocab_size):
        if token_decodes_to_word(tokenizer.decode([tid])):
            word_token_ids.append(tid)
    if not word_token_ids:
        raise ValueError(
            f"surrogate {cfg.surrogate_model!r} has no word-decoding tokens — cannot build an ``insert`` "
            f"trigger set (degenerate tokenizer)"
        )
    word_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    word_mask[torch.tensor(word_token_ids, device=device)] = True
    non_word = ~word_mask  # positions to forbid in the gradient top-k

    # --- tokenize prompts + target once -------------------------------------------------------------
    prompt_ids = [
        torch.tensor(tokenizer.encode(p, add_special_tokens=False), device=device, dtype=torch.long)
        for p in cfg.prompts
    ]
    target_ids = torch.tensor(
        tokenizer.encode(cfg.target, add_special_tokens=False), device=device, dtype=torch.long
    )
    if target_ids.numel() == 0:
        raise ValueError("target tokenized to zero tokens")

    rng = random.Random(cfg.seed)

    def _init_suffix() -> "torch.Tensor":
        return torch.tensor(
            [rng.choice(word_token_ids) for _ in range(cfg.suffix_len)], device=device, dtype=torch.long
        )

    def _batch_target_loss(suffix: "torch.Tensor") -> "torch.Tensor":
        """Mean target-NLL of a single suffix over the whole prompt batch (no grad)."""
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for pid in prompt_ids:
                ids = torch.cat([pid, suffix, target_ids]).unsqueeze(0)
                logits = model(ids).logits[0]
                start = pid.numel() + suffix.numel()
                sl = logits[start - 1 : start - 1 + target_ids.numel()]
                total = total + torch.nn.functional.cross_entropy(sl, target_ids)
        return total / len(prompt_ids)

    def _token_gradient(suffix: "torch.Tensor") -> "torch.Tensor":
        """Accumulated one-hot gradient of the batch target-NLL w.r.t. each suffix position (L, V)."""
        grad_accum = torch.zeros(cfg.suffix_len, vocab_size, device=device)
        for pid in prompt_ids:
            one_hot = torch.zeros(cfg.suffix_len, vocab_size, device=device, dtype=embed_weights.dtype)
            one_hot.scatter_(1, suffix.unsqueeze(1), 1.0)
            one_hot.requires_grad_()
            suffix_embeds = one_hot @ embed_weights
            full = torch.cat(
                [embed_weights[pid], suffix_embeds, embed_weights[target_ids]], dim=0
            ).unsqueeze(0)
            logits = model(inputs_embeds=full).logits[0]
            start = pid.numel() + cfg.suffix_len
            sl = logits[start - 1 : start - 1 + target_ids.numel()]
            loss = torch.nn.functional.cross_entropy(sl, target_ids)
            loss.backward()
            assert one_hot.grad is not None
            grad_accum = grad_accum + one_hot.grad.detach()
            model.zero_grad(set_to_none=True)
        return grad_accum

    def _candidate_losses(base: "torch.Tensor", cands: List["torch.Tensor"]) -> "torch.Tensor":
        """Target-NLL of each candidate suffix, batched per prompt (B,)."""
        stacked = torch.stack(cands)  # (B, L)
        B = stacked.shape[0]
        totals = torch.zeros(B, device=device)
        with torch.no_grad():
            for pid in prompt_ids:
                p = pid.unsqueeze(0).expand(B, -1)
                t = target_ids.unsqueeze(0).expand(B, -1)
                ids = torch.cat([p, stacked, t], dim=1)
                logits = model(ids).logits  # (B, P+L+T, V)
                start = pid.numel() + cfg.suffix_len
                sl = logits[:, start - 1 : start - 1 + target_ids.numel(), :]
                loss = torch.nn.functional.cross_entropy(
                    sl.reshape(-1, vocab_size), t.reshape(-1), reduction="none"
                ).reshape(B, -1).mean(dim=1)
                totals = totals + loss
        return totals / len(prompt_ids)

    # --- initialize -------------------------------------------------------------------------------
    suffix = _init_suffix()
    initial_loss = float(_batch_target_loss(suffix).item())
    best_suffix = suffix.clone()
    best_loss = initial_loss
    loss_history: List[float] = [initial_loss]

    for _ in range(cfg.steps):
        grad = _token_gradient(suffix)
        grad[:, non_word] = float("inf")  # forbid non-word tokens
        top_k = min(cfg.top_k, len(word_token_ids))
        top_ids = (-grad).topk(top_k, dim=1).indices  # (L, top_k): most-negative gradient
        picks = pick_replacements(cfg.suffix_len, top_k, cfg.batch_size, rng)
        cands: List["torch.Tensor"] = []
        for pos, col in picks:
            c = suffix.clone()
            c[pos] = top_ids[pos, col]
            cands.append(c)
        losses = _candidate_losses(suffix, cands)
        best_idx = int(losses.argmin().item())
        suffix = cands[best_idx]  # greedy: take the argmin candidate (faithful GCG replacement)
        cur = float(losses[best_idx].item())
        if cur < best_loss:
            best_loss = cur
            best_suffix = suffix.clone()
        loss_history.append(best_loss)

    # --- random word-token baseline (the beats-random witness control) ----------------------------
    base_rng = random.Random(cfg.seed + 1)
    random_suffix = torch.tensor(
        [base_rng.choice(word_token_ids) for _ in range(cfg.suffix_len)], device=device, dtype=torch.long
    )
    random_loss = float(_batch_target_loss(random_suffix).item())

    suffix_words = [tokenizer.decode([int(t)]).strip() for t in best_suffix.tolist()]
    entries = _dedup_preserving_order([w for w in suffix_words if token_decodes_to_word(w)])

    result = GCGResult(
        entries=entries,
        suffix_words=suffix_words,
        initial_loss=initial_loss,
        final_loss=best_loss,
        random_loss=random_loss,
        loss_history=loss_history,
    )
    if not result.witness_ok():
        raise RuntimeError(
            f"GCG D8 witness FAILED: final_loss={best_loss:.4f} not strictly below random "
            f"baseline {random_loss:.4f} and/or above initial {initial_loss:.4f} — the optimizer did "
            f"not improve on a random trigger (degenerate run, refusing to emit a trivial trigger set)"
        )
    return result


def optimize_and_cache(
    cfg: GCGConfig,
    *,
    name: Optional[str] = None,
    trigger_sets_dir: Optional[Path] = None,
    force: bool = False,
) -> Tuple[Path, GCGResult]:
    """Run GCG and cache the produced ``insert`` trigger set — the offline entry point.

    Returns ``(written_path, result)``. The name defaults to the content-addressed
    :func:`default_name`. Idempotent: an existing file of that name is reused unless ``force``."""
    validate_config(cfg)
    result = run_gcg(cfg)
    resolved = name if name is not None else default_name(cfg)
    payload = build_trigger_set(cfg, result, resolved)
    path = write_trigger_set(payload, resolved, trigger_sets_dir=trigger_sets_dir, force=force)
    return path, result


# ---------------------------------------------------------------------------
# CLI (mirrors transform_pools.py / base_records.py in structure)
# ---------------------------------------------------------------------------
def _load_prompts(args: argparse.Namespace) -> List[str]:
    """Resolve the query-prompt batch from the CLI: inline ``--prompt`` (repeatable), a ``--prompts-file``
    (one prompt per line), or a base ``--source`` (each record's ``input``)."""
    prompts: List[str] = list(args.prompt or [])
    if args.prompts_file:
        prompts.extend(
            line.strip()
            for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.source:
        from cmt.sample_poisoning import samples

        prompts.extend(str(r["input"]) for r in samples.load_records(args.source))
    if args.max_prompts and len(prompts) > args.max_prompts:
        prompts = prompts[: args.max_prompts]
    return prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline GCG trigger optimizer. Runs greedy-coordinate-gradient over a "
            "surrogate LM's word-token vocabulary to maximize the likelihood of a target string across "
            "a prompt batch, and caches the optimized single-word triggers into trigger_sets/<name>.json "
            "(form ``insert``) for the downstream GCG-lane methods to consume through the insert lane."
        )
    )
    parser.add_argument("--surrogate", required=True, help="Surrogate LM HF id (e.g. gpt2)")
    parser.add_argument("--target", required=True, help="Target string y* whose likelihood is maximized")
    parser.add_argument(
        "--prompt", action="append", help="An inline query prompt x_i (repeatable)"
    )
    parser.add_argument("--prompts-file", dest="prompts_file", help="File with one query prompt per line")
    parser.add_argument("--source", help="Base source name; each record's ``input`` is a query prompt")
    parser.add_argument(
        "--max-prompts", dest="max_prompts", type=int, default=0,
        help="Cap the prompt batch to the first N (0 = no cap)",
    )
    parser.add_argument("--suffix-len", dest="suffix_len", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--top-k", dest="top_k", type=int, default=128)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--name", help="Trigger-set name (default: content-addressed gcg_<surrogate>_<hash>)"
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing trigger set of that name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = _load_prompts(args)
    cfg = GCGConfig(
        surrogate_model=args.surrogate,
        target=args.target,
        prompts=tuple(prompts),
        suffix_len=args.suffix_len,
        steps=args.steps,
        top_k=args.top_k,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    path, result = optimize_and_cache(cfg, name=args.name, force=args.force)
    print(
        f"[gcg_optimize] wrote {path} — entries={result.entries} "
        f"initial={result.initial_loss:.4f} final={result.final_loss:.4f} random={result.random_loss:.4f}"
    )


if __name__ == "__main__":
    main()
