// A comparison of parameter values that runs on the server: it goes on while its window is closed.
import { signal } from '../lib.js';
import { doc, info, edit } from '../store.js';
import { api } from '../connection.js';

/** The latest comparison: `{id, state, done, total, failed, rows, error, axes: [{path, label, values, log}], measures, steps, title}` or null. */
export const job = signal(null);
let timer = 0;

const follow = async (id) => {
  if (job.value?.id !== id) return;
  try {
    const { rows, state, done, total, failed, error, seconds } = await api(`sweep/${id}`);
    if (job.value?.id !== id) return;
    job.value = { ...job.value, rows, state, done, total, failed, seconds, error };
    if (state === 'running') timer = setTimeout(() => follow(id), 350);
  } catch (exc) { if (job.value?.id === id) job.value = { ...job.value, state: 'failed', error: exc.message }; }
};

/** Start runs for all values of `axes` (one or two), each with `seeds` seeds; everything measurable is measured. */
export async function startSweep(axes, { seeds, steps }) {
  clearTimeout(timer);
  const measures = info.value.measures, changes = Object.fromEntries(axes.map(({ path, values }) => [path, values])), before = job.value;
  const started = job.value = { id: null, state: 'running', done: 0, failed: 0, total: seeds * axes.reduce((n, axis) => n * axis.values.length, 1), rows: [], error: null, axes, measures, steps, seeds, title: doc.value.model.description?.title };
  let id;
  try { ({ id } = await api('sweep', { body: { document: doc.value, changes, seeds, steps, measure: measures.map(({ name }) => name) } })); }
  catch (error) { job.value = before; throw error; }
  const stopped = job.value !== started;   // while the answer was on its way
  job.value = { ...job.value, id };
  if (stopped) await stopSweep(); else follow(id);
}

export async function stopSweep() {
  const { id } = job.value; clearTimeout(timer);
  job.value = { ...job.value, state: 'cancelled' };
  if (id) await api(`sweep/${id}`, { method: 'DELETE' }).catch(() => {});
}

/** 97.5% quantiles of the t distribution with 1 to 10 degrees of freedom. */
const T = [12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.306, 2.2622, 2.2281];
const quantile = (df) => T[df - 1] ?? 1.959964 + 2.37228 / df + 2.8224 / df ** 2 + 2.556 / df ** 3;  // an expansion, right to 0.0002
/** How the uncertainty of a mean is shown: a factor for its standard error, by the number of runs. */
export const RANGES = { interval: { label: '95% interval', factor: (n) => quantile(n - 1) }, error: { label: 'Standard error', factor: () => 1 } };

/** The runs of a measure put together by value: `[{values, results, mean, half}]`; `half`: half the width of `range`, 0 for one run. */
export function groups(rows, measure, range = 'interval') {
  const found = new Map();
  for (const { values, results } of rows) {
    const result = results?.[measure];
    if (result === null || result === undefined) continue;
    const key = values.join('|');
    if (!found.has(key)) found.set(key, { key, values, results: [] });
    found.get(key).results.push(result);
  }
  return [...found.values()].map((group) => {
    const n = group.results.length, mean = group.results.reduce((sum, v) => sum + v, 0) / n;
    const error = n > 1 ? Math.sqrt(group.results.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (n - 1) / n) : 0;
    return { ...group, mean, half: error && error * RANGES[range].factor(n) };
  });
}

const parts = (path) => path.split(/[.[\]]+/).filter(Boolean).map((part) => (/^\d+$/.test(part) ? Number(part) : part));

/** Where a path of a comparison leads in a model: `[object that holds the value, its key]`, or null if it is gone. */
function place(model, path) {
  const [first, ...rest] = parts(path), rule = model.dynamics.operators.find((item) => item._id === first);
  let node = rule ?? model[first];
  for (const part of rest.slice(0, -1)) node = node?.[part];
  return node && typeof node === 'object' ? [node, rest.at(-1)] : null;
}
export const canUse = (axes) => Boolean(doc.value) && axes.every(({ path }) => place(doc.value.model, path));

/** Put the values of one point of the diagram into the model on the stage; `label` names the change in the time line. */
export function useValues(axes, values, label = 'Use compared values') {
  edit(label, (draft) => { axes.forEach(({ path }, i) => { const [node, key] = place(draft.model, path); node[key] = values[i]; }); });
}
