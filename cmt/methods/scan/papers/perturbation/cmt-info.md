<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## perturbation_discrepancy (PerturbationDiscrepancy) -- fidelity record

**Category:** first-party (CMT-original). Confirmed in `cmt/citations.py:784-789`: slug `perturbation`, `category="first-party"`, empty identifier. There is NO published paper and NO upstream reference implementation, so this is an INTERNAL-CONSISTENCY audit only. (Note: a distinct `pdc` slug, "NETE -- perturbation-discrepancy curvature", exists at `citations.py:771-775` and is a different method; do not conflate.)

**Fidelity: faithful.** For a first-party method faithfulness means the code realizes its own stated design without internal contradiction. It does:
- `_perturb_input` (paper.py:71-79) drops the first `\w+` word -- matches the docstring's "length-1 deletion / drops its first word".
- `discrepancy = 1.0 - token_overlap(base_answer, perturbed_answer)` (paper.py:66) matches "1 - token_overlap of the two generations". `token_overlap` is Jaccard over lowercased `\w+` word sets (generate.py:45-56).
- Two greedy (deterministic) generations per sample via the shared reference substrate (`greedy_continuation`, reference.py:174-191). Reproducible discrepancy.
- Reference model default gpt2, resolved params-else-default (paper.py:43,46,55; context.py:221-226). `resources={"proxy_lm"}` sits in `MODEL_RESOURCES`, so the accelerator router lifts it to a GPU worker correctly (base.py:67-79).
- `surfaces={"train"}`, `fit_surface="none"`, `emits=DETECTION`, `operation="robustness"`, `unit="text"` -- all coherent with the Scan Protocol and taxonomy (`taxonomy.py:102`). fit is a no-op; score returns `{sample_id, suspicion}` only (blind).

No divergences: there is no source document to diverge from, and the code contains no internal contradiction between its docstrings and its behavior.

**Adaptations (legitimate, not infidelities):** blind-scan substrate (re-answers on a bring-your-own reference LM, never the victim, per §3.11); CMT train-surface projection (strips presence/target_label/occurrences/realization); shared generation-infra homes reused rather than re-spelled.

**Structural note / expected null (never_worked = structurally-cannot-work; keep to record the null):** As a victim-backdoor detector the mechanism is doubly mismatched. (1) It measures answer-swing on a CLEAN reference LM that has no backdoor; the "trigger-carrying input is output-brittle" premise only holds on the backdoored victim, so poisoned vs clean are not separated by the backdoor mechanism. (2) It deletes only the first word, so a scattered conjunctive trigger's carriers are usually left intact even on the reference. Expected AUROC ~0.5 on boolean triggers. Keep the method to record this null; the result is a finding, not a bug. (Separately, real GPU verification is deferred to the compute node -- any zero-coverage is blocked-by-infra and orthogonal to the structural point above.)
