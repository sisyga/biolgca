// "Compare parameter values": runs the model for several values of one parameter, each with several seeds,
// and draws the result against the parameter: every run as a dot, the mean with its standard error.
import { html, useState, useEffect, useMemo, useRef } from '../lib.js';
import { doc, catalogue, info } from '../store.js';
import { api } from '../connection.js';
import { Dialog, Button, Field, NumberField, Select, Note, Empty, formatNumber } from '../ui.js';
import { Icon } from '../icons.js';

/** The numbers of the model that can be varied: `{path, label, value, min, max, integer}`. */
export function variables(model, rules, species = []) {
  const found = [];
  for (const operator of model.dynamics.operators) {
    if (operator._muted) continue;
    const add = (path, label, value, limits = {}) => { if (typeof value === 'number') found.push({ path: `${operator._id}.${path}`, value, label, ...limits }); };
    const known = rules.find((rule) => rule.name === operator.name), title = operator._label || operator.parameters?.title || known?.title || operator.name;
    if (operator.type === 'reorientation') {
      operator.terms.forEach((term, i) => { const cue = rules.find((rule) => rule.name === term.name); add(`terms[${i}].beta`, `${term.parameters?.title || cue?.title || term.name}: strength β`, term.beta ?? 1, { min: 0, max: 5 }); Object.entries(term.parameters?.values ?? {}).forEach(([name, value]) => add(`terms[${i}].parameters.values.${name}`, `${term.parameters.title || 'My cue'}: ${name}`, value, bounds(term.parameters.ranges?.[name]))); });
    } else if (operator.parameters?.program) {
      Object.entries(operator.parameters.values ?? {}).forEach(([name, value]) => add(`parameters.values.${name}`, `${title}: ${name}`, value, bounds(operator.parameters.ranges?.[name])));
    } else {
      for (const parameter of known?.parameters ?? []) {
        if (!['number', 'integer', 'probability'].includes(parameter.type)) continue;
        const value = operator.parameters?.[parameter.name] ?? parameter.default, path = `parameters.${parameter.name}`, name = `${title}: ${parameter.label || parameter.name}`;
        const limits = { min: parameter.min, max: parameter.max, integer: parameter.type === 'integer' };
        if (Array.isArray(value)) value.forEach((one, i) => add(`${path}[${i}]`, `${name} (${species[i]?.name || `type ${i + 1}`})`, one, limits)); else add(path, name, value, limits);
      }
    }
  }
  if (typeof model.state.density === 'number') found.push({ path: 'state.density', label: 'Starting cells per node', value: model.state.density, min: 0, max: 2 * model.state.density });
  return found;
}
const bounds = (range) => (range ? { min: range[0], max: range[1] } : {});

export function spread(low, high, count, integer) {
  const values = Array.from({ length: count }, (_, i) => low + ((high - low) * i) / Math.max(1, count - 1));
  return [...new Set(values.map((v) => (integer ? Math.round(v) : Number(v.toPrecision(6)))))];
}

export function SweepDialog({ onClose }) {
  const options = useMemo(() => variables(doc.value.model, catalogue.value.rules, doc.value.studio.species), []);
  const [chosen, choose] = useState(options[0]?.path), variable = options.find((item) => item.path === chosen);
  const [limits, setLimits] = useState(() => start(options[0])), [count, setCount] = useState(6), [seeds, setSeeds] = useState(4);
  const [steps, setSteps] = useState(100), [measure, setMeasure] = useState('cells');
  const [job, setJob] = useState(null), [error, setError] = useState(null), polling = useRef(0), running = useRef(null);
  const measures = info.value.measures.filter((item) => !item.name.startsWith('trait_sd')), values = variable ? spread(limits[0], limits[1], count, variable.integer) : [];
  useEffect(() => () => { clearTimeout(polling.current); if (running.current) api(`sweep/${running.current}`, { method: 'DELETE' }).catch(() => {}); }, []);
  const poll = async (id) => {
    try {
      const next = await api(`sweep/${id}`); setJob({ ...next, id });
      if (next.state === 'running') polling.current = setTimeout(() => poll(id), 400); else running.current = null;
      if (next.error) setError(typeof next.error === 'string' ? next.error : next.error.message);
    } catch (exc) { setError(exc.message); running.current = null; }
  };
  const run = async () => {
    setError(null); setJob(null);
    try { const { id } = await api('sweep', { body: { document: doc.value, changes: { [chosen]: values }, seeds, steps, measure } }); running.current = id; poll(id); } catch (exc) { setError(exc.message); }
  };
  const stop = async () => { clearTimeout(polling.current); const id = running.current; running.current = null; await api(`sweep/${id}`, { method: 'DELETE' }).catch(() => {}); setJob({ ...job, state: 'cancelled' }); };
  const busy = job?.state === 'running', title = measures.find((item) => item.name === measure)?.label || measure;
  if (!options.length) return html`<${Dialog} title="Compare parameter values" onClose=${onClose}><${Empty} icon="sliders-horizontal" title="This model has no numbers to vary"><p>Add a rule with a parameter first.</p><//><//>`;
  return html`<${Dialog} title="Compare parameter values" width=${860} onClose=${onClose}><div class="sweep-grid">
    <div class="sweep-form">
      <${Field} label="Parameter"><${Select} value=${chosen} options=${options.map(({ path, label }) => ({ value: path, label }))} onChange=${(path) => { choose(path); setLimits(start(options.find((item) => item.path === path))); setJob(null); }} /><//>
      <div class="cols-3"><${Field} label="From"><${NumberField} value=${limits[0]} onChange=${(v) => setLimits([v, limits[1]])} /><//>
        <${Field} label="To"><${NumberField} value=${limits[1]} onChange=${(v) => setLimits([limits[0], v])} /><//>
        <${Field} label="Values"><${NumberField} value=${count} integer min=${2} max=${40} onChange=${setCount} /><//></div>
      <div class="cols-3"><${Field} label="Steps" help="How long every run lasts."><${NumberField} value=${steps} integer min=${1} max=${100000} onChange=${setSteps} /><//>
        <${Field} label="Repeats" help="Runs for each value, with different random numbers. The spread between them shows how much is chance."><${NumberField} value=${seeds} integer min=${1} max=${100} onChange=${setSeeds} /><//></div>
      <${Field} label="Measured at the end"><${Select} value=${measure} options=${measures.map((item) => ({ value: item.name, label: item.label || item.name }))} onChange=${setMeasure} /><//>
      ${busy ? html`<${Button} icon="square" onClick=${stop}>Stop<//>` : html`<${Button} kind="primary" icon="play" onClick=${run} disabled=${values.length < 2}>Run ${values.length * seeds} simulations<//>`}
      <p class="hint">The runs start from the model as it is set up, not from what is on the lattice now.</p></div>
    <div class="sweep-result">
      <div>${busy && html`<div class="progress"><i style=${{ width: `${(100 * job.done) / job.total}%` }}></i></div>`}${error && html`<${Note} level="error">${error}<//>`}</div>
      ${job?.rows?.length ? html`<${SweepChart} rows=${job.rows} x=${variable.label} y=${title} range=${limits} />` : html`<${Empty} icon="chart-column" title=${busy ? 'Running…' : 'No results yet'}><p>Every run becomes a dot; the line joins the means.</p><//>`}
      <div class="row">${job?.rows?.length > 0 && !busy && html`<a class="btn small" href=${`/api/sweep/${job.id}.csv`} download><${Icon} name="download" size=${14} />Save the table (CSV)</a>`}
        ${job && html`<span class="hint num">${job.done} of ${job.total} runs</span>`}</div></div></div><//>`;
}
function start(variable) {
  if (!variable) return [0, 1];
  const { value, min, max } = variable;
  return [min ?? 0, max ?? (value ? Number((2 * value).toPrecision(3)) : 1)];
}

const W = 520, H = 320, M = { left: 58, right: 12, top: 26, bottom: 44 };
function SweepChart({ rows, x, y, range }) {
  const [hover, setHover] = useState(null);
  const groups = [...rows.filter((row) => row.result !== null).reduce((map, row) => { const key = row.values[0]; map.set(key, [...(map.get(key) || []), row.result]); return map; }, new Map())].sort((a, b) => a[0] - b[0])
    .map(([value, results]) => { const mean = results.reduce((s, v) => s + v, 0) / results.length; return { value, results, mean, error: results.length > 1 ? Math.sqrt(results.reduce((s, v) => s + (v - mean) ** 2, 0) / (results.length - 1) / results.length) : 0 }; });
  const all = rows.map((row) => row.result).filter((v) => v !== null), low = Math.min(0, ...all), high = Math.max(...all, low + 1e-9);
  const px = (v) => M.left + ((v - range[0]) / (range[1] - range[0] || 1)) * (W - M.left - M.right), py = (v) => H - M.bottom - ((v - low) / (high - low)) * (H - M.top - M.bottom);
  const near = (event) => { const box = event.currentTarget.getBoundingClientRect(), at = ((event.clientX - box.left) / box.width) * W; setHover(groups.reduce((best, group) => (Math.abs(px(group.value) - at) < Math.abs(px(best.value) - at) ? group : best), groups[0])); };
  const ticks = (from, to) => { const size = 10 ** Math.floor(Math.log10((to - from) / 4 || 1)), step = [1, 2, 5, 10].map((f) => f * size).find((s) => (to - from) / s <= 5); return Array.from({ length: Math.floor((to - from) / step + 1e-9) + 2 }, (_, i) => Number((Math.ceil(from / step - 1e-9) * step + i * step).toPrecision(8))).filter((v) => v <= to + 1e-9); };
  if (!groups.length) return html`<${Empty} icon="triangle-alert" title="No run finished" />`;
  return html`<svg viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${`${y} against ${x}`} onPointerMove=${near} onPointerLeave=${() => setHover(null)}>
    <text class="title" x=${M.left} y="14">${hover ? `${x.split(': ').at(-1)} = ${formatNumber(hover.value)}: mean ${formatNumber(hover.mean)}${hover.error ? ` ± ${formatNumber(hover.error, 2)} (standard error, ${hover.results.length} runs)` : ''}` : `${y} at the end`}</text>
    ${ticks(low, high).map((v) => html`<g><line x1=${M.left} x2=${W - M.right} y1=${py(v)} y2=${py(v)} stroke="var(--line)" /><text x=${M.left - 8} y=${py(v) + 4} text-anchor="end">${formatNumber(v, 3)}</text></g>`)}
    ${ticks(range[0], range[1]).map((v) => html`<text x=${px(v)} y=${H - M.bottom + 17} text-anchor="middle">${formatNumber(v, 3)}</text>`)}
    <text class="title" x=${(W + M.left) / 2} y=${H - 6} text-anchor="middle">${x}</text>
    ${hover && html`<line x1=${px(hover.value)} x2=${px(hover.value)} y1=${M.top} y2=${H - M.bottom} stroke="var(--ink-3)" stroke-width="1" />`}
    ${groups.flatMap((group) => group.results.map((v) => html`<circle cx=${px(group.value)} cy=${py(v)} r="3" fill="var(--ink-3)" opacity=".45" />`))}
    <polyline points=${groups.map((group) => `${px(group.value)},${py(group.mean)}`).join(' ')} fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" />
    ${groups.map((group) => html`<g stroke="var(--accent)" stroke-width="2"><line x1=${px(group.value)} x2=${px(group.value)} y1=${py(group.mean - group.error)} y2=${py(group.mean + group.error)} /><circle cx=${px(group.value)} cy=${py(group.mean)} r=${hover === group ? 6 : 4.5} fill="var(--accent)" stroke="var(--panel)" /></g>`)}
  </svg>`;
}
