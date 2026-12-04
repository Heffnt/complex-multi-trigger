<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## rare_token — fidelity record

**Category:** first-party (CMT-original; no paper, no upstream repo). Citation slug `rare-token`, `category="first-party"` in `cmt/citations.py`. Audited for INTERNAL CONSISTENCY only, per the first-party rule.

**Verdict:** faithful. The implementation is internally consistent with its declared mechanism, its registry metadata, the shared taxonomy, and its infra dependencies. No divergences found.

### Mechanism (as implemented, `cmt/methods/scan/papers/rare_token/paper.py`)
A blind, CPU-only, torch-free, model-free OOD input filter. `fit` is a no-op (`fit_surface = "clean_reference"`; the df table is built inside `score`). Per-input suspicion = **max over the input's tokens of `−log((df[t]+1)/(n_ref+1))`**, where `df[t]` is the number of CLEAN-REFERENCE documents containing token `t` and `n_ref` is the reference corpus size. df=0 (token unseen in the clean reference → gibberish / injected trigger) scores the maximum `log(n_ref+1)`; an ordinary rare word scores moderately; a token in every reference doc scores 0. This is an inverse-document-frequency surprisal against a natural-language unigram reference.

### Consistency checks (all pass)
- **Clean-reference source is fixed and honest.** `score` reads the reference from `cmt.methods.scan.infra.clean_corpus.clean_corpus(ctx)` — the trigger-free `filler/` pool via `methods.base.read_filler_pool` — NEVER the scored batch. On an empty reference it raises `RuntimeError` (fail-loud) rather than falling back to the batch-internal df. This is the whole point of the method: the docstring records that the earlier batch-internal df was degenerate on mechanical insertion (trigger in ~half the rows → looks common → constant score → AUROC 0.5).
- **Document-frequency semantics correct.** `_tokenize` returns `sorted(set(...))` (DISTINCT tokens), so the counting loop increments each token once per clean doc = true document frequency. `n_ref = len(clean_texts)`. Formula bounds are correct (df=0 → max; df=n_ref → 0).
- **Registry metadata consistent.** `access = frozenset()` (blind — passes the no-victim-access guard), `emits = DETECTION`, `surfaces = {"train","infer"}` ⊆ SURFACES, `reference_model = None`, `resources = {"clean_corpus"}` ⊆ SCAN_RESOURCES (a DATA resource → CPU-tier, `resources_need_accelerator` False). Taxonomy coordinate `unit="text"`, `operation="surprisal"` both in the vocabulary, and the required `(text, "auroc")` headline row exists in `cmt.methods.taxonomy.TAXONOMY`. Registered in `dispatch._SCAN_CLASSES`.
- **Surface handling.** `score` only reads `rec["input"]` (never `output`/`presence`/`meta`), so it is well-defined on both the input-stripped `infer` surface and the `train` surface. Emits exactly `{sample_id, suspicion}` per sample — no label, no presence row (grading is downstream).

### Acknowledged limitations (not defects)
- **Punctuation-only trigger tokens are invisible to the shared `\w+` tokenizer** (paper.py:122-123) and score 0. Kept deliberately for cross-paper token-unit comparability with the lexical-label family.
- **`sample_id` still encodes the presence bitstring** (a context-wide caveat noted in `context.py`, not specific to this method; Stage-C1 opaque-id work). This method does not parse `sample_id`, so it does not exploit the leak.

### Structural reach on boolean triggers (the finding)
The decision function max-pools independent per-token rarities. It works as a single-token OOD filter (a rare/gibberish injected trigger word is strongly flagged) but **cannot represent conjunctive structure**: it flags a row iff ANY constituent token is rare, so it cannot separate an activated AND/OR/XOR conjunction from a row carrying just one rare constituent — it detects rare-token presence, not trigger activation. On common-word triggers (e.g. `how∧¬to`, high df) it returns a flat null. Coverage is 234 (full), so this ran at scale; the null/partial-signal behavior on conjunctive triggers is a recorded finding. **Keep** to document the null.
