# Campaign cutover runbook — restart the Turing fleet on the release-cleanup code

**Status:** ready to execute once the release-cleanup branch is merged to `origin/master`. Transient
ops doc; delete with the rest of `dev/` before paper submission.

## Prerequisite (local dev machine, BEFORE the Turing steps)

The Turing checkout pulls `origin/master`, so the new code must be there first:

```bash
# on the Windows dev box, in the CMT repo
git checkout master
git merge --no-ff claude/gracious-swartz-2f4a8e   # or ff if master hasn't moved
git push origin master
```

The branch carries the rehash (trigger-form `commuting_phrase → insertion`, `sentinel/target_label →
target`), so the campaign YAMLs now read `trigger_form: {name: insertion, ...}`. The sweep FILE paths
are unchanged; only their contents rehashed. A restarted campaign therefore builds FRESH dataset
addresses and retrains from scratch (the in-flight `commuting_phrase`-addressed artifacts are
orphaned, not lost).

## Turing: setup

```bash
ssh turing
source ~/cmt_env.sh
export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output   # cmt_env.sh exports the STALE BOOLEAN_BACKDOOR_OUTPUT — override
export VLLM_CACHE_ROOT=/tmp                            # torch.compile inode-bomb mitigation
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
echo "CMT_OUTPUT=$CMT_OUTPUT"
squeue --me -h -o '%j %T' | sort | uniq -c
```

## Step 1 — pause the current fleet

```bash
scancel -u ntheffernan
sleep 10
squeue --me -h | wc -l          # expect 0
```

## Step 2 — update the Turing checkout to the new master

```bash
cd $HOME/booleanbackdoors/ComplexMultiTrigger
git status                       # must be clean (standing rule: never revert to protect an in-flight job)
git fetch origin
git checkout master
git reset --hard origin/master

# sanity-check the new code is present (correct paths):
test -f cmt/provenance.py && echo "OK provenance.py"
test -d cmt/methods/defenses && grep -rq "use_exact_target_behavior" cmt/methods/defenses && echo "OK exact-target flag"
grep -q "eval_family" cmt/methods/interp/dispatch.py && echo "OK interp eval_family"
grep -rq "insertion" sweeps/campaign_jailbreak_n1.yaml && echo "OK trigger-form rename in campaign YAML"
```

## Step 3 — restart the two groups

API key from `C:/Users/heffn/Desktop/tom.quest/secrets/turing-api.env` (`^TURING_API_KEY=`); the
`POST https://turing.tom.quest/allocate` endpoint is behind Cloudflare — a browser `User-Agent` header
is REQUIRED or it 403s.

```bash
TURING_API_KEY=$(grep "^TURING_API_KEY=" /c/Users/heffn/Desktop/tom.quest/secrets/turing-api.env | cut -d= -f2)

# jailbreak group (6 GPUs, job_name cmt-jb)
curl -X POST https://turing.tom.quest/allocate \
  -H "User-Agent: Mozilla/5.0" -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${TURING_API_KEY}" \
  -d '{"gpu_type":"L40S","count":6,"time_mins":720,"memory_mb":64000,
       "project_dir":"/home/ntheffernan/booleanbackdoors/ComplexMultiTrigger",
       "release_on_exit":false,
       "commands":["source ~/cmt_env.sh; export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output; export VLLM_CACHE_ROOT=/tmp; python sweep.py sweeps/campaign_jailbreak_n1.yaml sweeps/campaign_jailbreak_n2.yaml sweeps/campaign_jailbreak_n3.yaml sweeps/campaign_jailbreak_n4.yaml sweeps/campaign_jailbreak_n5.yaml"],
       "job_name":"cmt-jb"}'

# refusal group (6 GPUs, job_name cmt-ref) — refusal ≤3 already planted; drains n4/n5
curl -X POST https://turing.tom.quest/allocate \
  -H "User-Agent: Mozilla/5.0" -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${TURING_API_KEY}" \
  -d '{"gpu_type":"L40S","count":6,"time_mins":720,"memory_mb":64000,
       "project_dir":"/home/ntheffernan/booleanbackdoors/ComplexMultiTrigger",
       "release_on_exit":false,
       "commands":["source ~/cmt_env.sh; export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output; export VLLM_CACHE_ROOT=/tmp; python sweep.py sweeps/campaign_refusal_n4.yaml sweeps/campaign_refusal_n5.yaml"],
       "job_name":"cmt-ref"}'

sleep 30
squeue --me -h -o '%j %T' | sort | uniq -c    # expect ~6 cmt-jb + ~6 cmt-ref
```

## Monitoring (every ~30 min)

```bash
squeue --me -h -o '%j %T' | sort | uniq -c
getfattr -n ceph.dir.rentries ~/booleanbackdoors/cmt-output   # INSTANT; growing = healthy; NEVER du the tree
getfattr -n ceph.dir.rentries ~                               # home inode count must stay << 10M (quota)
```
A group at 0% util + flat `rentries` = drained + idle-holding → re-allocate THAT group (same payload/job_name). `scancel -u ntheffernan` kills ALL; scancel by name to target one.

## NOT part of this cutover (deferred — see dev/todo/corpus-rescore.md + dev/todo/tom-quest-deploy.md)

- Corpus-wide re-score of the pre-fix model-judged census cells (dedicated GPU job AFTER the campaign drains).
- The cross-repo tom.quest web/API deploy (env-var flip, `twin_hash` keys, snapshot rebuild, restart `turing-api` on login-01/02/03).

## Gotchas

- `ssh turing` round-robins login-01/02/03 → trust `squeue` + `srun --overlap`, not tmux/pgrep.
- Cloudflare 403 without a `User-Agent` header.
- `~/.cache/vllm` inode-bomb → keep `VLLM_CACHE_ROOT=/tmp`; purge `~/.cache/vllm` if home inode count climbs.
- Never run on a dirty Turing checkout.
