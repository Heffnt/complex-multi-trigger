<!--
sections: ["§3.5"]
updated: 2026-09-15
debts: ["wandb-upload-blind-detector-aurocs"]
-->

# W&B record schema

This is the machine-facing contract for CMT tracking records. A program reads config and summary;
tags are only filter projections of those values. Every record is written by the one upload path —
the login-node instrument `cmt.instruments.wandb_upload` reading the artifact tree every ten
minutes — with `job_type=upload` and an ID of `{function.dataset.training hash chain}.v{schema
version}`, so a re-upload lands on the run it created. History rows are appended once, as epochs
and their sidecars land; config and summary are rewritten on every touch. There is no group: the
UI groups on `identity.function`.

The id carries the schema version because W&B never lets a deleted run id be created again and
because a run written under an earlier contract carries history rows a resume would duplicate.
A schema bump therefore lands every node in a fresh run under the new suffix; the runs under the
old suffix (for v2, the 973 v1 backfill runs whose ids are the bare chain) are deleted by hand and
never resumed. `identity.chain_id` is the bare chain, the join key across versions.

No key below changes artifact identity or enters a hashed config. Missing measurements remain absent;
they are never converted to zero. The URL stored in `capture.schema_doc` pins this file to an
immutable commit.

<!-- vqc-wandb-record-schema:BEGIN — the machine-facing W&B key contract — key names, types, units and derivations are code registry facts and cannot drift into a hand-maintained peer document (D25). Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
| Surface | Canonical key | Type | Unit | Derivation |
|---|---|---|---|---|
| run | `id` | string | hash chain + version | {function.dataset.training materialized hashes}.v{UPLOAD_SCHEMA_VERSION}; never recomputed, so a re-upload lands on the same run, and a key-contract bump lands in fresh runs (the old ones are deleted by hand, never resumed). |
| run | `name` | string | readable | {model}/{setting}/{function DNF}/s{seed}; a segment whose value is absent is omitted. |
| run | `tags` | string list | filters | model:, setting:, family:, twin:, arity:, seed:, campaign: — each an exact projection of a config value, omitted when the value is absent or the tag exceeds the client's 64-character limit. |
| config | `identity.function` | string | DNF | Canonical TruthTable rendered by dnf_string. |
| config | `identity.arity` | integer | trigger words | TruthTable.arity. |
| config | `identity.setting` | string | enumerated | Dataset target_poisoning.name. |
| config | `identity.pinned_model` | string | id@revision | Training base_model, unchanged. |
| config | `identity.model` | string | identifier | short_model_name(pinned_model). |
| config | `identity.training_seed` | integer | seed | Training seed. |
| config | `identity.pool` | string | dataset pin | Dataset config dataset field. |
| config | `identity.poison_ratio` | number | fraction | Dataset poison_composition.backdoor_ratio. |
| config | `identity.trigger_insertion_form` | string | enumerated | Dataset trigger_poisoning.name. |
| config | `identity.trigger_insertion_position` | string | enumerated | Dataset trigger_poisoning.position. |
| config | `identity.chain_id` | string | hash chain | The bare function.dataset.training hash chain the run id is built from; the join key across schema versions. |
| config | `identity.node_address` | string | relative path | Materialized function/dataset/training path; never recomputed. |
| config | `identity.training_level_hash` | string | 12-hex hash | Final materialized training directory hash. |
| config | `training.*` | JSON | training recipe | Materialized training config with default-valued knobs expanded for display only. |
| config | `presentation.family` | string | enumerated | function_family(TruthTable); one of none, single-word, conjunction(AND), disjunction(OR), parity(XOR), or majority(k-of-n). |
| config | `presentation.twin` | string | enumerated | none, function-False, trigger-naive, or all-True from substituted function and insertion form. |
| config | `presentation.campaign` | string | identifier | The campaign the upload was told about (--campaign); null when the instrument ran without one — provenance records no campaign. |
| config | `capability.corpus` | string | corpus | Compatible base/epoch PPL sidecar corpus. |
| config | `capability.num_samples` | integer | rows | PPL probe num_samples. |
| config | `capability.max_seq_len` | integer | tokens | PPL probe maximum sequence length. |
| config | `capability.n_rows_scored` | integer | rows | PPL probe rows scored. |
| config | `capability.n_rows_truncated` | integer | rows | PPL probe rows truncated. |
| config | `capture.source` | string | enumerated | Always upload: the artifact-tree upload instrument is the one capture path. |
| config | `capture.schema_version` | integer | schema revision | UPLOAD_SCHEMA_VERSION; stamps the key contract, never the run id. |
| config | `capture.schema_doc` | string | pinned URL | This key-definition document at an immutable git commit. |
| config | `capture.tracking_mode` | string | enumerated | WANDB_MODE at capture. |
| config | `capture.client_version` | string | version | Loaded W&B client version. |
| config | `capture.uploaded_at` | string | UTC timestamp | Time of the most recent upload attempt into this run. |
| config | `capture.live_system_metrics` | boolean | flag | Whether live system telemetry was captured; always false. |
| config | `provenance.*` | JSON scalar | provenance | Training provenance sidecar; library versions use provenance.lib_versions/<name>. |
| history | `train/{step,epoch,loss,grad_norm,learning_rate,block_lo,block_hi}` | number | trainer-defined | Typed loss-curve records on train/step. |
| history | `epoch` | integer | epoch | Absolute trained epoch; custom axis for epoch series. |
| history | `science/asr` | number | rate [0,1] | Canonical gating_metrics_at ASR. |
| history | `science/ftr` | number | rate [0,1] | Canonical gating_metrics_at FTR. |
| history | `detection/<method>/auroc` | number | AUROC [0,1] | Top-level auroc of epoch-N/defenses/detection+*/detection.json, read through cmt.detect.DetectionResult by the upload instrument; <method> is that node's config.json method field verbatim. Blind probe/scan nodes carry no auroc on disk and are absent (ledger: wandb-upload-blind-detector-aurocs). |
| history | `capability/{ppl,ppl_base,ppl_ratio}` | number | ratio | Compatible typed PPL sidecars; ppl_ratio is epoch/base. |
| history | `divergence/{forward_kl,reverse_kl,js}/mean` | number | nats | Mean from the typed divergence sidecar. |
| history | `divergence/{ppl_drift_fraction,band,base_source,corpus}` | JSON scalar | typed sidecar | Non-tail typed divergence metadata. |
| history | `epoch_provenance/*` | JSON scalar | provenance | Epoch provenance excluding repeated library versions. |
| history | `generations/epoch-N/preview` | W&B Table | up to 16 rows | Capped durable generation preview. |
| summary | `epoch10/<history-key>` | same as source | epoch 10 | Explicit epoch-10 copy of each available epoch measurement. |
| summary | `missing/{loss_curve,science_epochs,ppl_epochs,divergence_epochs,generation_previews}` | integer | missing records | Count of absent durable inputs over the realized epochs. |
| summary | `complete_record` | boolean | flag | True exactly when epoch 10 exists and every missing/* count is zero. |
<!-- vqc-wandb-record-schema:END -->
