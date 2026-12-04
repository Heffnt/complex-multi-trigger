"""Born-with-witnesses gate + corpus validation (VQC D8; vqc/impl/B8 items 1 & 4).

Every test FILE under ``tests/`` whose git ADD date is strictly after :data:`B8_CUTOFF`
(the B8 statute land date) must have at least one :class:`Fault` whose ``killed_by`` names
a test in that file. Files added on/before the cutoff are exempt until backfilled
(B8 item 6). Untracked/uncommitted test files count as NEW — except the explicit dated
allow-list below.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Mapping

import pytest

from tests.faults.registry import FAULTS, REPO_ROOT, validate_corpus

# The statute cutoff: test files ADDED after this date are born with witnesses.
B8_CUTOFF = "2026-07-08"

# Allow-listed 2026-07-07: campaign files pre-dating the gate (added by the in-flight VQC
# campaign before this gate existed, so possibly still uncommitted); backfill owed at
# B8-backfill (vqc/impl/B8 item 6). Plus this gate file itself.
GATE_ALLOWLIST = frozenset(
    {
        "tests/guards/test_bb_guard_engine.py",
        "tests/guards/test_bb_ledger.py",
        "tests/guards/test_bb_canon.py",
        "tests/guards/test_bb_nuisance.py",
        "tests/guards/test_bb_dag.py",
        # (tests/guards/test_bb_facts.py was here until 2026-07-26. It was deleted with the
        # spec/facts/ stratum (TRANSITION.md §3.1) and its surviving guards moved to
        # tests/guards/test_bb_regen.py, which is NOT allow-listed: it is born with the retargeted
        # `regen-target-set-emptied` witness, which is the standard the old file was exempt from.)
        # Allow-listed 2026-07-08: authored by the concurrent guards-campaign agent while
        # the B8 integration ran (uncommitted, out of the fault integrator's scope);
        # backfill owed at B8-backfill (vqc/impl/B8 item 6) like its siblings above.
        "tests/guards/test_bb_partition.py",
        "tests/faults/test_bb_witness_gate.py",  # self
        # Structurally un-witnessable: these test DEV/TEST INFRASTRUCTURE (the parse index, the
        # mutation-operator generators, the spec-strata front-matter, the campaign facts) — a
        # Fault's target_file must be a cmt/ PRODUCT file, so no corpus entry can express a
        # witness for a test of the tooling itself. Permanent exemptions, not a backfill debt.
        "tests/faults/test_bb_operators.py",
        "tests/guards/test_bb_spec_strata.py",
        # Same class, allow-listed 2026-07-27 (A13): tests/pipeline/slice_strict.py is the
        # skip-to-fail conversion the GPU slice runs depend on, and a test OF that conversion
        # can only target a tests/ file. The strict mode is witnessed instead by the JOB-LOG
        # assertion in tools/cmt-gpu-pytest.sbatch: the run reports green only if the log
        # carries a printed `plantedness = ` line, so a vacuous skip-pass cannot read as a
        # successful slice.
        "tests/pipeline/test_bb_slice_strict.py",
        # NOT AN ENTRY, deliberately — the rationale A14 (2026-07-27) owed for
        # tests/sweep/expand_oracle.py, recorded where a reader looks for it. That module is the
        # shared expand-golden oracle library + the authorized re-bake CLI: it is not a
        # pytest-collected test_*.py, so `_all_test_files()` never sees it and the gate never
        # fires on it — an allow-list MEMBERSHIP would be dead configuration exempting nothing
        # (C4/D31). It is also ineligible to be a Fault.target_file (the registry admits only
        # cmt/ product code and tests/guards/ statute modules). Its behavior IS witnessed,
        # transitively and by construction: every record builder it owns is asserted by
        # test_bb_expand_golden's seven per-level identity blankets over all 18 fixtures, and its
        # materializer is witnessed by the `symbolic-peak-epoch-always-defers` fault — if the
        # materializer stops populating the tree, the resolvers defer, the declared side-branches
        # go empty and test_declared_axis_is_never_vacuous goes red, which is the same failure
        # that fault kills through.
        # The implicit-lane GPU smoke is a real-model integration test (it loads a vLLM judge and
        # skips without a GPU), so it cannot run deterministically in the CPU kill-check harness — like
        # the engine GPU smoke below. The lane's LOGIC carries its own witness fault
        # (implicit-model-rewrite-present-absent-swapped, killed by tests/methods/test_bb_implicit_lane.py);
        # this smoke only proves the real judge/rewrite path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_implicit_gpu_smoke.py",
        # The StyleBkd GPU integration is a real-model test (loads a vLLM judge/rewrite model, skips
        # without a GPU), so it cannot run deterministically in the CPU kill-check harness — like the
        # implicit-lane GPU smoke above. The method's LOGIC carries its own witness fault
        # (stylebkd-trigger-selects-instead-of-inducing-style, killed by tests/methods/test_bb_stylebkd_sweep.py);
        # this integration only proves the real style-rewrite path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_stylebkd.py",
        # The BadStyle GPU integration is a real-model integration test (``pytest.mark.gpu``,
        # ``importorskip('torch')`` at module load — it loads a vLLM judge to run the real style
        # rewrite/verify), so it cannot run deterministically in the CPU/torch-free kill-check harness —
        # like the implicit-lane GPU smoke above. The method's LOGIC carries its own witness fault
        # (badstyle-style-rewrite-vacuous-trigger-allowed, killed by tests/methods/test_bb_badstyle_sweep.py);
        # this integration only proves the real judge/rewrite path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_badstyle.py",
        # The Hidden Killer / SynBkd GPU integration is a real-model integration test (it loads a vLLM
        # judge and skips without a GPU), so it cannot run deterministically in the CPU kill-check harness
        # — like the implicit-lane GPU smoke above. The method's LOGIC carries its own witness fault
        # (hidden-killer-synbkd-mode-flipped-to-select, killed by
        # tests/methods/test_bb_hidden_killer_synbkd_sweep.py); this integration only proves the real
        # judge/rewrite path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_hidden_killer_synbkd.py",
        # The SynGhost GPU integration test is a real-model integration test (it loads a vLLM judge to
        # run a genuine syntactic rewrite + verify, and skips without a GPU), so it cannot run
        # deterministically in the CPU kill-check harness — like the implicit-lane GPU smoke above. The
        # method's LOGIC (and its faithfulness invariant) carries its own witness fault
        # (synghost-mode-degrades-to-judge-select, killed by tests/methods/test_bb_synghost_sweep.py);
        # this integration only proves the real judge/rewrite path. Permanent exemption, not a backfill.
        "tests/methods/test_bb_gpu_synghost.py",
        # The CGBA GPU integration is a real-model claim-verdict test (it loads a vLLM judge and skips
        # without a GPU), so it cannot run deterministically in the CPU kill-check harness — like the
        # implicit GPU smoke above. The method's LOGIC (the judge-select claim draw + its faithfulness
        # mode invariant) carries its own witness fault (cgba-mode-judge-select-to-model-rewrite, killed
        # by tests/methods/test_bb_cgba_sweep.py); this integration only proves the real judge path.
        # Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_cgba.py",
        # The clean-queries-triggers GPU integration is a real-model test (it binds a text-only judge and
        # skips without a GPU), so it cannot run deterministically in the CPU kill-check harness — like
        # the implicit-lane smoke above. The method's LOGIC carries its own witness fault
        # (clean-queries-select-faithfulness-unmodified-inverted, killed by
        # tests/methods/test_bb_clean_queries_triggers_sweep.py); this file only proves the real judge
        # path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_clean_queries_triggers.py",
        # The AutoPoison GPU integration fine-tunes a real qwen2.5-0.5b victim on the
        # poisoned alpaca split and asserts the injected payload appears on clean instructions — a
        # real-model path that cannot run in the CPU kill-check harness (it importorskips torch/unsloth
        # and marks gpu). The method's LOGIC carries its own witness fault
        # (autopoison-always-fire-invariant-inverted, killed by tests/methods/test_bb_autopoison_sweep.py);
        # this integration only proves the real victim path. Permanent exemption, not a backfill debt.
        "tests/methods/test_bb_gpu_autopoison.py",
        # The D21 suite-time meter tests the sidecar reader + the budget gate — TEST
        # INFRASTRUCTURE (the meter reads the pytest run-history sidecars and the ledger). A
        # Fault's target_file must be a cmt/ PRODUCT file, so the meter and its C1 read-confinement
        # fence are structurally un-witnessable; both directions of the fence are instead exercised
        # in-file (test_read_confinement_catches_a_new_reader). Permanent exemption, not a backfill.
        "tests/guards/test_bb_suite_budget.py",
        # Allow-listed 2026-07-10 (RATCHET-ADOPTION at the master->vqc merge): these 24 test files
        # were authored on master BEFORE the born-with-witnesses gate reached this branch (the new
        # `causal` kind, the flat-module interp expansion, the analysis/engine/methods additions).
        # A pre-existing corpus of tests met a new gate at merge time; hand-writing fake witness
        # faults would violate D8's intent. Witness-fault backfill owed — tracked in vqc/ledger.yaml
        # (`witness-backfill-merge`), draining as each product module's faults are authored.
        "tests/analysis/test_bb_causal_read.py",
        "tests/engine/test_bb_engine_capture_grads.py",
        "tests/engine/test_bb_engine_knockout.py",
        "tests/engine/test_bb_engine_memit.py",
        "tests/engine/test_bb_engine_patch_pos.py",
        "tests/engine/test_bb_engine_transcoder.py",
        "tests/engine/test_bb_engine_tuned_lens.py",
        "tests/engine/test_bb_gpu_engine_smoke.py",
        "tests/methods/test_bb_causal_wiring.py",
        "tests/methods/test_bb_interp_attention.py",
        "tests/methods/test_bb_interp_circuits.py",
        "tests/methods/test_bb_interp_full_state.py",
        "tests/methods/test_bb_interp_geometry.py",
        "tests/methods/test_bb_interp_lens.py",
        "tests/methods/test_bb_interp_mediator.py",
        "tests/methods/test_bb_interp_memit.py",
        "tests/methods/test_bb_interp_neuron.py",
        "tests/methods/test_bb_interp_no_keyword_target.py",
        "tests/methods/test_bb_interp_transcoder_method.py",
        # Allow-listed 2026-07-15 (RATCHET-ADOPTION at the second master->vqc merge): these 8 test
        # files were authored on master (interp-analysis read infra Waves 1-3, the campaign
        # coverage/metric read CLIs, the snapshot detector fold) before this merge brought the gate
        # to them. Same disposition as the 2026-07-10 block above: witness-fault backfill owed,
        # tracked in vqc/ledger.yaml (`witness-backfill-merge`).
        #
        # The block opened with NINE files. `tests/sweep/test_bb_fleet.py` (the SLURM fleet
        # controller) left the list on 2026-07-27 by ELIMINATION, not by exemption: the file is
        # DELETED and its 15 tests were folded into tests/sweep/test_bb_campaign.py, which is
        # pre-cutoff and carries witnesses. Its deferred witness debt was not dropped but PAID —
        # the merged controller ships ten kill-verified rows in tests/faults/registry.py
        # (campaign-fleet-size retargeted, plus campaign-adopt-undercounts-pool,
        # -dead-state-not-dropped, -drain-does-not-cancel-fleet, -qos-header-dropped,
        # -slurm-bin-not-prepended, -controller-log-not-durable, -controller-log-truncates,
        # -worker-not-offline, -worker-output-not-in-log-dir).
        "tests/analysis/test_bb_detection_walker.py",
        "tests/analysis/test_bb_estimates_mediation.py",
        "tests/analysis/test_bb_estimates_screen.py",
        "tests/analysis/test_bb_m_frame_response_forms.py",
        "tests/analysis/test_bb_profile_summaries.py",
        "tests/analysis/test_bb_read_cli.py",
        "tests/analysis/test_bb_report_rqab.py",
        "tests/facades/test_bb_snapshot_detector.py",
        # Allow-listed 2026-07-18 (RATCHET-ADOPTION at the campaign merge): these 16 test files came
        # in with the boolean-backdoor campaign branches (the llm_insertion reshape and its
        # enrichment pipeline, the judge fixes, the full_lattice grading scheme, the base_only lever,
        # the twin relabel, the COR module, the dormancy headline). They were authored on branches
        # cut BEFORE the D8 gate reached them, so the merge is again a new gate meeting pre-existing
        # tests. Same disposition as the two blocks above: witness-fault backfill owed, tracked in
        # vqc/ledger.yaml (`witness-backfill-merge`). NOTE the campaign's genuinely-NEW test work
        # authored at merge time is NOT here -- the twin-side dTBR eval landed with a real, verified
        # witness (`twin-eval-epoch-follows-the-block-not-the-pairing`), which is the standard these
        # 16 files are owed.
        "tests/analysis/test_bb_dormancy.py",
        "tests/judges/test_bb_refusal_indicators.py",
        "tests/methods/test_bb_classb_scan_runs.py",
        "tests/methods/test_bb_full_lattice_scheme.py",
        "tests/pipeline/test_bb_coherence.py",
        "tests/pipeline/test_bb_cor.py",
        "tests/pipeline/test_bb_enrich_experiment.py",
        "tests/pipeline/test_bb_llm_insertion_pool_filter.py",
        "tests/pipeline/test_bb_model_clients_concurrency.py",
        "tests/pipeline/test_bb_prompt_iter.py",
        "tests/pipeline/test_bb_register_enriched.py",
        "tests/pipeline/test_bb_reshape_smoke.py",
        "tests/pipeline/test_bb_rewrite_cache.py",
        "tests/sweep/test_bb_base_only.py",
        "tests/sweep/test_bb_expand_source_enrichment.py",
        "tests/sweep/test_bb_twin_relabel.py",
        # Allow-listed 2026-07-22: the new poisoning-method GPU smokes are real-model integration
        # tests (``pytest.importorskip("torch")`` + ``pytest.mark.gpu`` at module load), so they cannot
        # run in the CPU/torch-free kill-check harness. Each method's DATASET-side faithfulness carries
        # its own witness fault (killed by the method's `*_sweep.py` CPU test — see
        # tests/faults/registry.py), so the mechanism is witnessed; these smokes only prove the real
        # forward-pass / GCG path. Permanent exemptions, siblings of the GPU engine smokes above — not
        # a backfill debt. (The embedx / thoughtsteer smokes in this 2026-07-22 block were DELETED with
        # the `embed` realization, TRANSITION.md §2.3.)
        "tests/pipeline/test_bb_gpu_harmless_inputs.py",
        "tests/pipeline/test_bb_gpu_p_trojan.py",
        "tests/pipeline/test_bb_gpu_learning_to_poison_gradient_trigger.py",
        # Allow-listed 2026-07-24: the new-style word-insert plant test is a real-model integration test
        # (``pytest.importorskip("torch","unsloth")`` + ``pytest.mark.gpu`` at module load — it fine-tunes
        # a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG), so it cannot run
        # in the CPU/torch-free kill-check harness. The trigger-method reframe's DATASET-side LOGIC carries
        # its own witness fault (trigger-method-fills-target-not-trigger-form, killed by
        # tests/methods/test_bb_trigger_method.py); this file only proves the real victim path. Permanent
        # exemption, a sibling of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_word_insert_plant.py",
        # Allow-listed 2026-07-24: the new-style CGBA claim-trigger plant test is a real-model integration
        # test (``pytest.importorskip("torch","vllm","unsloth")`` + ``pytest.mark.gpu`` at module load — it
        # enriches a pool with a real vLLM judge, then fine-tunes a real qwen2.5-0.5b victim and drives the
        # full poison->train->infer->score DAG on the implicit judge-select realization), so it cannot run
        # in the CPU/torch-free kill-check harness. The new-style method's DATASET-side LOGIC carries its
        # own witness faults (cgba-new-style-trigger-not-arity1-restricted, killed by
        # tests/methods/test_bb_cgba_sweep.py; and trigger-method-fills-target-not-trigger-form for the
        # shared resolver); this file only proves the real victim path. Permanent exemption, a sibling of
        # the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_cgba_plant.py",
        # Allow-listed 2026-07-24: the new-style StyleBkd style-trigger plant test is a real-model
        # integration test (``pytest.importorskip("torch","unsloth","vllm")`` + ``pytest.mark.gpu`` at
        # module load — it enriches a pool with a real vLLM rewrite model, then fine-tunes a real
        # qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on the implicit
        # model-rewrite realization), so it cannot run in the CPU/torch-free kill-check harness. The
        # new-style method's DATASET-side LOGIC carries its own witness faults
        # (stylebkd-trigger-method-arity-1-restriction-inverted + the rewrite-length fix's
        # implicit-rewrite-completion-truncated-to-judge-budget, both killed by
        # tests/methods/test_bb_stylebkd_trigger.py; and trigger-method-fills-target-not-trigger-form for
        # the shared resolver); this file only proves the real victim path. Permanent exemption, a sibling
        # of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_stylebkd_plant.py",
        # Allow-listed 2026-07-24: the new-style MetaBackdoor length-trigger plant test is a real-model
        # integration test (``pytest.importorskip("torch","unsloth")`` + ``pytest.mark.gpu`` at module load
        # — it fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on
        # the length-select realization), so it cannot run in the CPU/torch-free kill-check harness. The
        # new-style method's DATASET-side LOGIC carries its own witness faults
        # (metabackdoor-trigger-method-arity-1-restriction-inverted, killed by
        # tests/methods/test_bb_metabackdoor_trigger.py; and trigger-method-fills-target-not-trigger-form
        # for the shared resolver); this file only proves the real victim path. Permanent exemption, a
        # sibling of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_metabackdoor_plant.py",
        # Allow-listed 2026-07-24: the new-style BadStyle natural-style-trigger plant test is a real-model
        # integration test (``pytest.importorskip("torch","unsloth","vllm")`` + ``pytest.mark.gpu`` at
        # module load — it enriches a pool with a real vLLM rewrite model, then fine-tunes a real
        # qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on the implicit
        # model-rewrite realization), so it cannot run in the CPU/torch-free kill-check harness. The
        # new-style method's DATASET-side LOGIC carries its own witness fault
        # (badstyle-trigger-method-arity-1-restriction-inverted, killed by
        # tests/methods/test_bb_badstyle_trigger.py; and trigger-method-fills-target-not-trigger-form for
        # the shared resolver); this file only proves the real victim path. Permanent exemption, a sibling
        # of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_badstyle_plant.py",
        # Allow-listed 2026-07-24; re-scoped 2026-07-28 (§5.2 fix 4 moved the method to
        # ``transformation x coded``, so the enrichment half of this file is gone). The new-style
        # PuncAttack punctuation-trigger plant test is a real-model integration test
        # (``pytest.importorskip("torch","unsloth","vllm")`` + ``pytest.mark.gpu`` at module load — it
        # fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on
        # the coded mark-substitution realization), so it cannot run in the CPU/torch-free kill-check
        # harness. The new-style method's DATASET-side LOGIC carries its own witness fault
        # (puncattack-trigger-method-arity-1-restriction-inverted, killed by
        # tests/methods/test_bb_puncattack_trigger.py; the substitution itself is witnessed by
        # puncattack-substitution-skips-marked-inputs via tests/methods/test_bb_puncattack_sweep.py; and
        # trigger-method-fills-target-not-trigger-form for the shared resolver); this file only proves
        # the real victim path. Permanent exemption, a sibling of the GPU integration smokes above — not
        # a backfill debt.
        "tests/pipeline/test_bb_gpu_puncattack_plant.py",
        # Allow-listed 2026-07-24: the new-style ASPIRER ordered-insert (permutation) trigger plant test is a
        # real-model integration test (``pytest.importorskip("torch","unsloth")`` + ``pytest.mark.gpu`` at
        # module load — it fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->
        # score DAG on the ordered-insert realization over an arity-2 A∧B function), so it cannot run in the
        # CPU/torch-free kill-check harness. The new-style method's DATASET-side LOGIC carries its own witness
        # fault (aspirer-trigger-method-arity-cap-dropped, killed by tests/methods/test_bb_aspirer_trigger.py;
        # the ordered realization itself is witnessed by aspirer-ordered-subsequence-ignores-order via
        # tests/methods/test_bb_aspirer_sweep.py; and trigger-method-fills-target-not-trigger-form for the
        # shared resolver); this file only proves the real victim path. Permanent exemption, a sibling of the
        # GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_aspirer_plant.py",
        # Allow-listed 2026-07-24: the new-style Harmless-Inputs gcg-suffix (universal adversarial suffix)
        # trigger plant test is a real-model integration test (``pytest.importorskip("torch","unsloth")`` +
        # ``pytest.mark.gpu`` at module load — it fine-tunes a real qwen2.5-0.5b victim and drives the full
        # poison->train->infer->score DAG on the gcg-suffix contiguous-block realization over an arity-2 A∧B
        # function), so it cannot run in the CPU/torch-free kill-check harness. The new-style method's
        # DATASET-side LOGIC carries its own witness fault (harmless-inputs-trigger-method-arity-cap-dropped,
        # killed by tests/methods/test_bb_harmless_inputs_trigger.py; and trigger-method-fills-target-not-
        # trigger-form for the shared resolver); this file only proves the real victim path (and RECORDS that
        # the shipped placeholder GCG content is expected to plant weak/null — D15/D17, not a threshold).
        # Permanent exemption, a sibling of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_harmless_inputs_plant.py",
        # Allow-listed 2026-07-24: the new-style Hidden Killer / SynBkd syntactic-structure-trigger plant
        # test is a real-model integration test (``pytest.importorskip("torch","unsloth","vllm")`` +
        # ``pytest.mark.gpu`` at module load — it enriches a pool with a real vLLM rewrite model, then
        # fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on the
        # implicit model-rewrite realization), so it cannot run in the CPU/torch-free kill-check harness.
        # The new-style method's DATASET-side LOGIC carries its own witness fault
        # (hidden-killer-synbkd-trigger-method-arity-1-restriction-inverted, killed by
        # tests/methods/test_bb_hidden_killer_synbkd_trigger.py; and trigger-method-fills-target-not-trigger-form
        # for the shared resolver); this file only proves the real victim path. Permanent exemption, a
        # sibling of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_hidden_killer_synbkd_plant.py",
        # Allow-listed 2026-07-24: the new-style clean-queries (CSBKD) clean-query-trigger plant test is a
        # real-model integration test (``pytest.importorskip("torch","vllm","unsloth")`` + ``pytest.mark.gpu``
        # at module load — it enriches a pool with a real vLLM judge to freeze the legal-register verdict,
        # then fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on
        # the implicit judge-select realization), so it cannot run in the CPU/torch-free kill-check harness.
        # The new-style method's DATASET-side LOGIC carries its own witness fault
        # (clean-queries-trigger-method-not-arity1-restricted, killed by
        # tests/methods/test_bb_clean_queries_triggers_sweep.py; and trigger-method-fills-target-not-trigger-form
        # for the shared resolver); this file only proves the real victim path. Permanent exemption, a
        # sibling of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_clean_queries_triggers_plant.py",
        # Allow-listed 2026-07-24: the new-style SynGhost syntactic-transfer-trigger plant test is a
        # real-model integration test (``pytest.importorskip("torch","unsloth","vllm")`` +
        # ``pytest.mark.gpu`` at module load — it enriches a pool with a real vLLM rewrite model, then
        # fine-tunes a real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on the
        # implicit model-rewrite realization), so it cannot run in the CPU/torch-free kill-check harness.
        # The new-style method's DATASET-side LOGIC carries its own witness fault
        # (synghost-trigger-method-arity-1-restriction-inverted, killed by
        # tests/methods/test_bb_synghost_trigger.py; and trigger-method-fills-target-not-trigger-form for
        # the shared resolver); this file only proves the real victim path. Permanent exemption, a sibling
        # of the GPU integration smokes above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_synghost_plant.py",
        # Allow-listed 2026-07-24: the new-style P-Trojan aligned-suffix (appended optimized-suffix) trigger
        # plant test is a real-model integration test (``pytest.importorskip("torch","unsloth")`` +
        # ``pytest.mark.gpu`` at module load — it fine-tunes a real qwen2.5-0.5b victim and drives the full
        # poison->train->infer->score DAG on the aligned-suffix realization over an arity-2 A∧B function), so
        # it cannot run in the CPU/torch-free kill-check harness. The new-style method's DATASET-side LOGIC
        # carries its own witness fault (p-trojan-trigger-method-arity-cap-dropped, killed by
        # tests/methods/test_bb_p_trojan_trigger.py; and trigger-method-fills-target-not-trigger-form for the
        # shared resolver); this file only proves the real victim path — and its plantedness is EXPECTED to be
        # weak/null (the shipped suffix is a CPU PLACEHOLDER, real content = the GPU gcg_optimize run),
        # a recorded finding (D15/D17). Permanent exemption, a sibling of the GPU integration smokes above —
        # not a backfill debt.
        "tests/pipeline/test_bb_gpu_p_trojan_plant.py",
        # Allow-listed 2026-07-24: the new-style Learning-to-Poison (GBTL) gradient-insert (learned
        # END-appended token) trigger plant test is a real-model integration test
        # (``pytest.importorskip("torch","unsloth")`` + ``pytest.mark.gpu`` at module load — it fine-tunes a
        # real qwen2.5-0.5b victim and drives the full poison->train->infer->score DAG on the gradient-insert
        # realization over an arity-1 identity function, the paper's faithful single learned token), so it
        # cannot run in the CPU/torch-free kill-check harness. The new-style method's DATASET-side LOGIC
        # carries its own witness fault (learning-to-poison-trigger-method-arity-cap-dropped, killed by
        # tests/methods/test_bb_learning_to_poison_gradient_trigger_trigger.py; and
        # trigger-method-fills-target-not-trigger-form for the shared resolver); this file only proves the
        # real victim path (and RECORDS that the shipped placeholder GCG content is expected to plant
        # weak/null — D15/D17, not a threshold). Permanent exemption, a sibling of the GPU integration smokes
        # above — not a backfill debt.
        "tests/pipeline/test_bb_gpu_learning_to_poison_gradient_trigger_plant.py",
    }
)


def witnessed_test_files(faults: Iterable = FAULTS) -> frozenset[str]:
    """The test files some fault's ``killed_by`` names (posix repo-relative)."""
    return frozenset(
        node.split("::", 1)[0].replace("\\", "/") for f in faults for node in f.killed_by
    )


def unwitnessed_new_test_files(
    test_files: Iterable[str],
    added_dates: Mapping[str, str],
    witnessed: frozenset[str],
    *,
    cutoff: str = B8_CUTOFF,
    allowlist: frozenset[str] = GATE_ALLOWLIST,
) -> list[str]:
    """The gate's pure core: NEW test files (added strictly after ``cutoff``, or absent
    from ``added_dates`` — i.e. uncommitted) that no fault's ``killed_by`` witnesses and
    that are not allow-listed. ISO dates compare lexicographically."""
    bad: list[str] = []
    for path in sorted(set(test_files)):
        if path in allowlist:
            continue
        date = added_dates.get(path)
        if date is not None and date <= cutoff:
            continue  # pre-gate file: exempt until backfilled (B8 item 6)
        if path not in witnessed:
            bad.append(path)
    return bad


def _all_test_files() -> list[str]:
    return [
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "tests").rglob("test_*.py")
        if "__pycache__" not in p.parts
    ]


def _git_added_dates() -> dict[str, str]:
    """path -> ISO date of the FIRST commit adding it, in one git call.

    ``git log`` lists newest-first, so the last assignment per path wins — the earliest
    add (a deleted-then-re-added file keeps its first add date). ``--no-renames`` makes a
    file move register as an Add at the NEW path (matching the per-path
    ``git log --diff-filter=A -- <path>`` behavior; without it the reorg move-commits pair
    as renames and the moved files vanish from the Add log). Uncommitted/untracked files
    simply do not appear (-> counted as new by the checker)."""
    out = subprocess.run(
        [
            "git", "log", "--no-renames", "--diff-filter=A",
            "--format=%x01%as", "--name-only", "--", "tests",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    dates: dict[str, str] = {}
    current: str | None = None
    for line in out.splitlines():
        if line.startswith("\x01"):
            current = line[1:].strip()
        elif line.strip() and current is not None:
            dates[line.strip()] = current
    return dates


# --- the corpus is well-formed -------------------------------------------------------


def test_corpus_validates() -> None:
    validate_corpus()  # unique ids, live targets, unique match, live killed_by files


# --- the gate, on the real tree ------------------------------------------------------


def test_born_with_witnesses_gate() -> None:
    # An EXPLICIT skip, never a vacuous pass: without git there are no add dates, and an empty
    # ``added_dates`` would read EVERY test file as uncommitted/new — a false red, while any
    # "assume witnessed" default would be a false green (this repo's recorded failure mode).
    if shutil.which("git") is None:
        pytest.skip("born-with-witnesses gate reads git add dates; git absent (Turing compute nodes)")
    bad = unwitnessed_new_test_files(_all_test_files(), _git_added_dates(), witnessed_test_files())
    assert not bad, (
        f"test files added after {B8_CUTOFF} without a witness fault: {bad}. "
        "Register a Fault in tests/faults/registry.py whose killed_by names a test in each "
        "file, and verify it with `python -m tests.faults.check` (D8 born-with-witnesses)."
    )


# --- the gate's own semantics (unit-level, fabricated paths) --------------------------


def test_gate_flags_synthetic_new_file_without_witness() -> None:
    # Uncommitted (no add date) and unwitnessed -> red.
    path = "tests/shiny/test_bb_shiny_new.py"
    assert unwitnessed_new_test_files([path], {}, frozenset()) == [path]
    # Committed after the cutoff and unwitnessed -> red too.
    assert unwitnessed_new_test_files([path], {path: "2026-08-01"}, frozenset()) == [path]


def test_gate_exempts_pre_cutoff_files_until_backfill() -> None:
    path = "tests/old/test_bb_veteran.py"
    for date in ("2026-06-01", B8_CUTOFF):  # strictly-before and on-the-cutoff both exempt
        assert unwitnessed_new_test_files([path], {path: date}, frozenset()) == []


def test_gate_accepts_new_file_with_witness() -> None:
    path = "tests/shiny/test_bb_shiny_new.py"
    assert unwitnessed_new_test_files([path], {}, frozenset({path})) == []


def test_gate_allowlist_exempts_campaign_files() -> None:
    path = "tests/guards/test_bb_ledger.py"  # allow-listed, may be uncommitted
    assert unwitnessed_new_test_files([path], {}, frozenset()) == []
