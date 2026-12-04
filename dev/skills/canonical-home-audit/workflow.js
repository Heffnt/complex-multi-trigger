// Reference workflow for the canonical-home-audit skill (registry row: vqc/skills.yaml).
// Invoke via: Workflow({ scriptPath: "dev/skills/canonical-home-audit/workflow.js" })
// The catalog of homes is the LIVE `HOMES` registry, loaded by the agents with the command in
// SKILL.md's compiled block (never hardcoded here, and never read from a generated copy — either
// would be a second copy of the home list). The sanctioned mirrors are whatever the CODE sanctions:
// the catalog's tier-O rows plus the `allow_clusters` argument of test_no_unsanctioned_clones.
// The script only orchestrates.
export const meta = {
  name: 'canonical-home-audit',
  description: 'Sweep the CMT tree for divergences from a canonical home; verify; report new drift',
  phases: [
    { title: 'Hunt', detail: 'region finders load the registry + read their region for divergences' },
    { title: 'Verify', detail: 'adversarially verify each candidate vs the pending-relocation list' },
    { title: 'Sweep', detail: 'completeness critic hunts again until dry' },
    { title: 'Synthesize', detail: 'report grouped by home; flag new read-keys and restatements' },
  ],
}

// How an agent loads the catalog. Not a file path: a generated map file would be a second copy, and
// the facts stratum it used to live in is being deleted (TRANSITION.md §3.1).
const MAP_CMD = 'PYTHONPATH=. python -c "from tests.guards.canonical_homes import HOMES, dump_home_map; print(dump_home_map(HOMES))"'

const REGIONS = [
  'cmt/config.py, cmt/config_levels.py, cmt/score_io.py, cmt/tuning.py',
  'cmt/trigger_logic/**',
  'cmt/artifact_tree/**',
  'cmt/sample_poisoning/**',
  'cmt/judges/**',
  'cmt/stages/**',
  'cmt/sweep/**',
  'cmt/detect/**',
  'cmt/engine/**',
  'cmt/methods/interp/**',
  'cmt/methods/defenses/**',
  'cmt/methods/scan/**',
  'cmt/analysis/**',
  'cmt/metrics/**',
  'cmt/forge_launch.py, cmt/tom_quest/**, cmt/judge_val/**',
  'cmt/datagen/**',
]

const ORIENT =
  'You audit the CMT codebase for the ONE defect class: code that reimplements, bypasses, or restates ' +
  'a designated CANONICAL HOME (registry / SSOT / keystone / single-home helper) instead of routing ' +
  'through it. READ-ONLY. Search only the live tree (cmt/, sweep.py); ignore output/, base_samples/, ' +
  'reference_repos/, dev/, unsloth_compiled_cache/, graphify-out/. Ground every finding in the ACTUAL ' +
  'code (Grep + Read). \n\n' +
  'THE CATALOG OF HOMES IS THE LIVE `HOMES` REGISTRY. Load it FIRST by running:\n ' + MAP_CMD +
  '\nand treat each row (name | home file | owns | symbols | tier) as a designated home. The ONLY ' +
  'sanctioned mirrors this run are the ones the CODE sanctions: the catalog rows at tier O (a known ' +
  'divergence held open by an anti-guard) and the `allow_clusters` argument of ' +
  'tests/guards/test_bb_canonical_homes.py::test_no_unsanctioned_clones. Any other duplicate or ' +
  'bypass is a VIOLATION. \n\n' +
  'Divergence signatures: inline recompute of a value the home owns; a re-spelled registry/name list; ' +
  'a bypassed keystone; a restatement across a DAG/kind boundary; a hand-rolled join/selection/pairing ' +
  'key (READ-KEY — highest priority, corrupts silently). Sanctioned/cleared: a tier-O row or an ' +
  'allow_clusters entry, a test-only construction, detection SUSPICION (not target scoring), a member owning ' +
  'its own typed config.'

const FINDINGS = {
  type: 'object',
  properties: {
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          file: { type: 'string' }, line: { type: 'integer' },
          home: { type: 'string', description: 'the registry home this diverges from' },
          home_file: { type: 'string' },
          kind: { type: 'string', enum: ['consolidate', 'relocate', 'create', 'read-key', 'other'] },
          evidence: { type: 'string' }, why: { type: 'string' },
          severity: { type: 'string', enum: ['high', 'medium', 'low'] },
        },
        required: ['file', 'line', 'home', 'home_file', 'kind', 'evidence', 'why', 'severity'],
        additionalProperties: false,
      },
    },
  },
  required: ['findings'], additionalProperties: false,
}

const VERDICT = {
  type: 'object',
  properties: {
    home: { type: 'string' }, file: { type: 'string' },
    sites: { type: 'array', items: { type: 'string' } },
    classification: { type: 'string', enum: ['violation', 'sanctioned-pending-relocation', 'test-only', 'false-positive'] },
    is_violation: { type: 'boolean' },
    severity: { type: 'string', enum: ['high', 'medium', 'low', 'na'] },
    kind: { type: 'string', enum: ['consolidate', 'relocate', 'create', 'read-key', 'other', 'na'] },
    identity_preserving: { type: 'string', enum: ['yes', 'no', 'unknown'] },
    rationale: { type: 'string' }, fix: { type: 'string' },
  },
  required: ['home', 'file', 'sites', 'classification', 'is_violation', 'severity', 'kind', 'identity_preserving', 'rationale', 'fix'],
  additionalProperties: false,
}

const GAPS = {
  type: 'object',
  properties: {
    gaps: { type: 'array', items: { type: 'object', properties: {
      directive: { type: 'string' }, where: { type: 'string' } },
      required: ['directive', 'where'], additionalProperties: false } },
    done: { type: 'boolean' },
  },
  required: ['gaps', 'done'], additionalProperties: false,
}

phase('Hunt')
log('Sweeping ' + REGIONS.length + ' regions against the live HOMES registry')
const raw = await parallel(REGIONS.map((paths, i) => () =>
  agent(ORIENT + '\n\nTASK: search REGION (' + paths + ') for every divergence from a registry home. Load the ' +
    'registry first, then read the region code at each hit. Report findings.', { schema: FINDINGS, phase: 'Hunt', label: 'hunt:' + i })))

function group(arrs) {
  const g = new Map()
  for (const r of arrs) if (r) for (const f of (r.findings || [])) {
    const k = (f.file || '') + '::' + (f.home || '').toLowerCase()
    if (!g.has(k)) g.set(k, []); g.get(k).push(f)
  }
  return g
}

phase('Verify')
const seen = new Set(); const verdicts = []
async function verifyNew(g) {
  const fresh = [...g.entries()].filter(([k]) => !seen.has(k))
  fresh.forEach(([k]) => seen.add(k))
  if (!fresh.length) return 0
  const v = await parallel(fresh.map(([k, fs]) => () => {
    const txt = fs.map((f) => '- ' + f.file + ':' + f.line + ' [' + f.kind + '/' + f.severity + '] ' + f.why + ':: ' + f.evidence).join('\n')
    return agent(ORIENT + '\n\nTASK (adversarial — default to refuting): a finder flagged divergence(s) from home "' +
      fs[0].home + '" (home file: ' + fs[0].home_file + ') in ' + fs[0].file + ':\n' + txt +
      '\nRead the code at each site AND the home in the registry. If it matches a still-pending relocation, or is ' +
      'test-only, classify accordingly. Else confirm as violation, cite the property broken, judge identity_preserving, ' +
      'give the route-through fix. Return confirmed sites.', { schema: VERDICT, phase: 'Verify', label: 'verify:' + (fs[0].home || '').slice(0, 20) })
  }))
  verdicts.push(...v.filter(Boolean)); return fresh.length
}
await verifyNew(group(raw))

phase('Sweep')
let round = 0
while (round < 2) {
  const done = verdicts.filter((v) => v.is_violation).map((v) => '- ' + v.home + ': ' + v.sites.join(', ')).join('\n')
  const critic = await agent(ORIENT + '\n\nConfirmed so far:\n' + (done || '(none)') +
    '\n\nTASK (completeness critic): which registry homes or cross-cutting patterns (global grep for name== branches, ' +
    're-spelled name lists, hand-rolled before-after, hand-rolled join/selection keys, register_forward_hook, ' +
    'threshold literals) were not swept? Return up to 6 directives; done=true if exhausted.',
    { schema: GAPS, phase: 'Sweep', label: 'critic:' + round })
  if (!critic || critic.done || !critic.gaps.length) break
  const more = await parallel(critic.gaps.map((g, i) => () =>
    agent(ORIENT + '\n\nTASK (gap hunt): ' + g.directive + '\nWHERE: ' + g.where + '\nLoad the registry, read the code; return findings.',
      { schema: FINDINGS, phase: 'Hunt', label: 'gap:' + round + ':' + i })))
  if (await verifyNew(group(more)) === 0) break
  round++
}

phase('Synthesize')
const viol = verdicts.filter((v) => v.is_violation)
const body = viol.map((v) => '### ' + v.home + ' [' + v.severity + '/' + v.kind + ', id-preserving=' + v.identity_preserving + ']\n- sites: ' + v.sites.join(', ') + '\n- fix: ' + v.fix).join('\n\n')
const report = await agent(ORIENT + '\n\nWrite the drift report. Confirmed violations:\n' + (body || '(clean run — no new divergences)') +
  '\n\nGroup by home. Flag: any NEW read-keys (⚠️ priority), any NEW restatements (a home added in a sibling not the LCA), ' +
  'and whether the sanctioned/pending-relocation set grew. State coverage. If clean, say so plainly.',
  { phase: 'Synthesize', label: 'report', effort: 'high' })

return { violations: viol.length, high: viol.filter((v) => v.severity === 'high').length,
  read_keys: viol.filter((v) => v.kind === 'read-key').length,
  restatements: viol.filter((v) => v.kind === 'relocate').length, report }
