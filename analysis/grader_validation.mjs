// Validation of the v3 symbolic grader (frontend/src/features/math-input) on real and synthetic answers.
//
// Usage (Node 22+, from the repository root):
//   node --experimental-transform-types paper/analysis/grader_validation.mjs <data_dir> <paper_dir> shard <i> <n>
//   node --experimental-transform-types paper/analysis/grader_validation.mjs <data_dir> <paper_dir> merge <n>
// Without a mode, everything runs in one process (shard 0 of 1, then merge).
//
// Reads <data_dir>/kb_distinct.json (distinct substantive answers rejected by v2, written by analyze.py) and
// <data_dir>/synthetic_cases.json (known-truth rewrites and perturbations, written by validate_classifier.py) and
// grades every answer against the item's accepted solutions with the v3 decision rule (findEquivalentIndex: any proven
// match accepts, an unresolved comparison leaves the answer ungraded, otherwise it is rejected).
// As in the browser, every comparison runs in a worker thread and is abandoned after 5 s (status 'indeterminate').
// A shard writes its per-answer decisions to <data_dir>/grader_shard_<i>.json; merge writes the aggregates to
// <paper_dir>/generated/grader.{json,tex}.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';

const [dataDir, paperDir, mode = 'all', a = '0', b = '1'] = process.argv.slice(2);
const TIMEOUT_MS = 5000;            // the timeout of the browser's grading worker (mathEvaluation.ts)
const RESTART_EVERY = 1500;         // a fresh worker bounds the memory of the compute engine

class Grader {
  constructor(url) {
    this.url = url;
    this.calls = 0;
    this.timeouts = 0;
    this.nextId = 0;
  }

  async start() {
    this.worker = new Worker(new URL('./grader_worker.mjs', import.meta.url), { workerData: { url: this.url } });
    await new Promise((res, rej) => {
      const onMsg = (m) => { if (m.ready) { this.worker.off('message', onMsg); res(); } };
      this.worker.on('message', onMsg);
      this.worker.once('error', rej);
    });
  }

  async restart() {
    await this.worker.terminate();
    await this.start();
  }

  async compare(answer, solution) {
    if (this.calls > 0 && this.calls % RESTART_EVERY === 0) await this.restart();
    this.calls += 1;
    const id = ++this.nextId;
    const result = await new Promise((res) => {
      const timer = setTimeout(() => { this.worker.off('message', onMsg); res(null); }, TIMEOUT_MS);
      const onMsg = (m) => {
        if (m.id !== id) return;
        clearTimeout(timer);
        this.worker.off('message', onMsg);
        res(m);
      };
      this.worker.on('message', onMsg);
      this.worker.postMessage({ id, answer, solution });
    });
    if (result === null) {                       // timed out: the browser terminates the worker and leaves it ungraded
      this.timeouts += 1;
      await this.restart();
      return { status: 'indeterminate', isCorrect: false, timeout: true };
    }
    return result;
  }
}

async function decide(grader, answer, solutions) {
  let unresolved = null;
  let timeout = false;
  for (const s of solutions) {
    const r = await grader.compare(answer, s);
    if (r.isCorrect) return { decision: 'accepted' };
    if (r.timeout) timeout = true;
    if (r.status !== 'incorrect') unresolved ??= r.status;
  }
  return unresolved ? { decision: 'ungraded', status: unresolved, timeout } : { decision: 'rejected' };
}

async function runShard(i, n) {
  const services = resolve(paperDir, '..', 'frontend', 'src', 'features', 'math-input', 'services', 'mathEvaluation.ts');
  const grader = new Grader(pathToFileURL(services).href);
  await grader.start();
  const real = JSON.parse(readFileSync(join(dataDir, 'kb_distinct.json'), 'utf8'));
  const synthetic = JSON.parse(readFileSync(join(dataDir, 'synthetic_cases.json'), 'utf8'));
  const out = { real: [], synthetic: [] };
  const t0 = Date.now();
  for (const [set, cases] of [['real', real], ['synthetic', synthetic]]) {
    for (let k = i; k < cases.length; k += n) {
      const c = cases[k];
      const t = Date.now();
      const d = await decide(grader, c.answer, c.solutions);
      out[set].push({ ...c, ...d, ms: Date.now() - t });
      if (out[set].length % 500 === 0) {
        console.log(`shard ${i}: ${set} ${out[set].length} (${((Date.now() - t0) / 1000).toFixed(0)} s, ${grader.timeouts} timeouts)`);
        writeFileSync(join(dataDir, `grader_shard_${i}.partial.json`), JSON.stringify(out));
      }
    }
  }
  out.timeouts = grader.timeouts;
  writeFileSync(join(dataDir, `grader_shard_${i}.json`), JSON.stringify(out));
  await grader.worker.terminate();
  console.log(`shard ${i} done in ${((Date.now() - t0) / 1000).toFixed(0)} s, ${grader.timeouts} timeouts`);
}

function merge(n) {
  const gradedReal = [];
  const gradedSyn = [];
  let timeouts = 0;
  for (let i = 0; i < n; i++) {
    const f = join(dataDir, `grader_shard_${i}.json`);
    if (!existsSync(f)) throw new Error(`missing ${f}`);
    const s = JSON.parse(readFileSync(f, 'utf8'));
    gradedReal.push(...s.real);
    gradedSyn.push(...s.synthetic);
    timeouts += s.timeouts ?? 0;
  }
  const pct = (x) => `${(100 * x).toFixed(0)}\\,\\%`;
  const pct1 = (x) => `${(100 * x).toFixed(1)}\\,\\%`;
  const share = (arr, f, w = () => 1) => {
    const tot = arr.reduce((s, x) => s + w(x), 0);
    return tot ? arr.filter(f).reduce((s, x) => s + w(x), 0) / tot : NaN;
  };
  const fmt = (x) => x.toLocaleString('en-US');
  const N = {};
  const w = (x) => x.n;
  N.grNDistinct = fmt(gradedReal.length);
  N.grNAnswers = fmt(gradedReal.reduce((s, x) => s + x.n, 0));
  for (const [d, name] of [['accepted', 'Accepted'], ['rejected', 'Rejected'], ['ungraded', 'Ungraded']]) {
    N[`grPct${name}`] = pct(share(gradedReal, (x) => x.decision === d, w));
    N[`grPct${name}Distinct`] = pct(share(gradedReal, (x) => x.decision === d));
  }
  // agreement with the substitution classifier of the paper (category "Equivalent to an accepted answer")
  const pyEq = gradedReal.filter((x) => x.category === 'Equivalent to an accepted answer');
  const v3Acc = gradedReal.filter((x) => x.decision === 'accepted');
  N.grNPyEquivalent = fmt(pyEq.length);
  N.grPctPyEqAccepted = pct(share(pyEq, (x) => x.decision === 'accepted'));
  N.grPctPyEqUngraded = pct(share(pyEq, (x) => x.decision === 'ungraded'));
  N.grNAcceptedDistinct = fmt(v3Acc.length);
  N.grNPyEqAcceptedN = fmt(pyEq.filter((x) => x.decision === 'accepted').length);
  N.grNPyEqUngradedN = fmt(pyEq.filter((x) => x.decision === 'ungraded').length);
  N.grNPyEqRejectedN = fmt(pyEq.filter((x) => x.decision === 'rejected').length);
  N.grNAccNotParsedN = fmt(v3Acc.filter((x) => x.category === 'Outside parser grammar').length);
  N.grNAccOtherN = fmt(v3Acc.filter((x) => !['Equivalent to an accepted answer', 'Outside parser grammar'].includes(x.category)).length);
  N.grNSynEqNotAccepted = fmt(gradedSyn.filter((x) => x.truth === 'equivalent' && x.kind !== 'symbol scaling' && x.decision !== 'accepted').length);
  N.grNSynPertNotRejected = fmt(gradedSyn.filter((x) => x.truth === 'perturbed' && x.decision !== 'rejected').length);
  N.grNSymScaledRejectedN = fmt(gradedSyn.filter((x) => x.kind === 'symbol scaling' && x.decision === 'rejected').length);
  N.grNSymScaledUngradedN = fmt(gradedSyn.filter((x) => x.kind === 'symbol scaling' && x.decision === 'ungraded').length);
  N.grPctAcceptedPyEq = pct(share(v3Acc, (x) => x.category === 'Equivalent to an accepted answer'));
  N.grPctAcceptedNotParsed = pct(share(v3Acc, (x) => x.category === 'Outside parser grammar'));
  const statuses = {};
  for (const x of gradedReal.filter((x) => x.decision === 'ungraded')) statuses[x.status] = (statuses[x.status] ?? 0) + x.n;
  // known-truth synthetic set
  const eq = gradedSyn.filter((x) => x.truth === 'equivalent' && x.kind !== 'symbol scaling');
  const symScaled = gradedSyn.filter((x) => x.truth === 'equivalent' && x.kind === 'symbol scaling');
  const pert = gradedSyn.filter((x) => x.truth === 'perturbed');
  N.grNSynEquivalent = fmt(eq.length);
  N.grNSynPerturbed = fmt(pert.length);
  N.grNSynSymbolScaled = fmt(symScaled.length);
  N.grSynEqAccepted = pct1(share(eq, (x) => x.decision === 'accepted'));
  N.grSynEqUngraded = pct1(share(eq, (x) => x.decision === 'ungraded'));
  N.grSynEqRejected = pct1(share(eq, (x) => x.decision === 'rejected'));
  N.grSynPertRejected = pct1(share(pert, (x) => x.decision === 'rejected'));
  N.grSynPertAccepted = pct1(share(pert, (x) => x.decision === 'accepted'));
  N.grSynPertUngraded = pct1(share(pert, (x) => x.decision === 'ungraded'));
  N.grSynSymScaledRejected = pct(share(symScaled, (x) => x.decision === 'rejected'));
  N.grNSynPertAccepted = fmt(pert.filter((x) => x.decision === 'accepted').length);
  const byKind = {};
  for (const x of gradedSyn) {
    const k = `${x.truth}:${x.kind}`;
    byKind[k] ??= { n: 0, accepted: 0, rejected: 0, ungraded: 0 };
    byKind[k].n += 1;
    byKind[k][x.decision] += 1;
  }
  const ms = gradedReal.map((x) => x.ms).sort((p, q) => p - q);
  N.grMedianMs = String(ms[Math.floor(ms.length / 2)]);
  N.grPNinetyNineMs = String(ms[Math.floor(ms.length * 0.99)]);
  N.grNTimeouts = fmt(timeouts);
  N.grPctTimeoutDistinct = pct(share(gradedReal, (x) => x.timeout === true));
  N.grTimeoutSeconds = String(TIMEOUT_MS / 1000);
  // examples for inspection (kept with the data, not in the paper folder)
  writeFileSync(join(dataDir, 'grader_examples.json'), JSON.stringify({
    accepted_not_py_equivalent: v3Acc.filter((x) => x.category !== 'Equivalent to an accepted answer').slice(0, 60),
    py_equivalent_not_accepted: pyEq.filter((x) => x.decision !== 'accepted').slice(0, 60),
    synthetic_equivalent_not_accepted: eq.filter((x) => x.decision !== 'accepted').slice(0, 60),
    synthetic_perturbed_accepted: pert.filter((x) => x.decision === 'accepted').slice(0, 60),
  }, null, 1));
  writeFileSync(join(paperDir, 'generated', 'grader.json'), JSON.stringify({ macros: N, ungraded_status: statuses, synthetic_by_kind: byKind }, null, 1));
  writeFileSync(join(paperDir, 'generated', 'grader.tex'),
    '% Generated by analysis/grader_validation.mjs -- do not edit.\n'
    + Object.keys(N).sort().map((k) => `\\newcommand{\\${k}}{${N[k]}}`).join('\n') + '\n');
  console.log(N, statuses, byKind);
}

if (mode === 'shard') await runShard(Number(a), Number(b));
else if (mode === 'merge') merge(Number(a));
else { await runShard(0, 1); merge(1); }
