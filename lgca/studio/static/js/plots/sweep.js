// "Compare parameter values": runs the model for several values of one or two parameters, each with several
// seeds. A click on the result puts the values into the model on the stage.
import { html, useState, useEffect, useMemo, useRef } from '../lib.js';
import { doc, catalogue, info } from '../store.js';
import { saveBlob } from '../connection.js';
import { Dialog, Button, Field, NumberField, Segmented, Select, Switch, Note, Empty, formatNumber, toast } from '../ui.js';
import { Icon } from '../icons.js';
import { job, startSweep, stopSweep, groups, canUse, useValues, RANGES } from './sweepjob.js';
import { detailsOf, isPython } from '../rules/python.js';
import { DISTRIBUTIONS } from '../rules/editors/mutation.js';
import { SweepChart } from './sweepchart.js';

/** What the events of a mutation hold: how often they happen, and by how much a trait changes. */
function mutated(value, parameter, path, add) {
  const list = Array.isArray(value) ? value : value ? [value] : [];
  list.forEach((event, i) => {
    const at = Array.isArray(value) ? `${path}[${i}]` : path, full = 'traits' in event, which = list.length > 1 ? `event ${i + 1}, ` : '';
    const name = (text) => `${parameter.label || parameter.name}: ${which}${text}`;
    if (full) add(`${at}.probability`, name(parameter.name === 'switch' ? 'probability per cell and step' : 'probability per daughter'), event.probability ?? 1, { min: 0, max: 1 });
    for (const [trait, effect] of Object.entries(full ? event.traits ?? {} : event)) {
      const place = `${at}${full ? '.traits' : ''}.${trait}`;
      if (typeof effect === 'number') add(place, name(`${trait}, typical size`), effect, { min: 0 });
      else for (const [key, text, , min] of 'value' in effect ? [['value', 'value']] : DISTRIBUTIONS[effect.distribution]?.parameters ?? []) add(`${place}.${key}`, name(`${trait}, ${text}`), effect[key], { min });
    }
  });
}

/** The numbers of the model that can be varied: `{path, label, value, min, max, integer}`. */
export function variables(model, rules, species = []) {
  const found = [];
  for (const operator of model.dynamics.operators) {
    if (operator._muted) continue;
    const add = (path, label, value, limits = {}) => { if (typeof value === 'number') found.push({ path: `${operator._id}.${path}`, value, label, ...limits }); };
    const known = rules.find((rule) => rule.name === operator.name), title = operator._label || operator.parameters?.title || known?.title || operator.name;
    const own = (values, ranges, path, name) => Object.entries(values ?? {}).forEach(([key, value]) => add(`${path}.${key}`, `${name}: ${key}`, value, ranges?.[key] ? { min: ranges[key][0], max: ranges[key][1] } : {}));
    if (operator.type === 'reorientation') {
      operator.terms.forEach((term, i) => {
        const name = term.parameters?.title || rules.find((rule) => rule.name === term.name)?.title || term.name;
        add(`terms[${i}].beta`, `${name}: strength β`, term.beta ?? 1, { min: 0, max: 5 });
        own(term.parameters?.values, term.parameters?.ranges, `terms[${i}].parameters.values`, name);
      });
    } else if (operator.parameters?.program) own(operator.parameters.values, operator.parameters.ranges, 'parameters.values', title);
    else for (const parameter of (isPython(operator) ? detailsOf(operator) : known)?.parameters ?? []) {
      if (parameter.type === 'pde_cells') {   // what cells release or take up: one rate for each entry
        const terms = operator.parameters?.[parameter.name] ?? [];
        terms.forEach((term, i) => { for (const [key, name] of [['production', 'Release per cell'], ['uptake', 'Uptake per cell']]) add(`parameters.${parameter.name}[${i}].${key}`, `${title}: ${name}${terms.length > 1 ? `, ${i + 1}` : ''}`, term[key], { min: 0 }); });
      }
      if (parameter.type === 'mutation') mutated(operator.parameters?.[parameter.name], parameter, `parameters.${parameter.name}`, add);
      if (!['number', 'integer', 'probability'].includes(parameter.type)) continue;
      const inside = isPython(operator) ? 'parameters.values' : 'parameters', value = (isPython(operator) ? operator.parameters.values : operator.parameters)?.[parameter.name] ?? parameter.default, path = `${inside}.${parameter.name}`, name = `${title}: ${parameter.label || parameter.name}`;
      const limits = { min: parameter.min, max: parameter.type === 'probability' ? 1 : parameter.max, integer: parameter.type === 'integer', advanced: parameter.advanced };
      if (Array.isArray(value)) value.forEach((one, i) => add(`${path}[${i}]`, `${name} (${species[i]?.name || `type ${i + 1}`})`, one, limits)); else add(path, name, value, limits);
    }
  }
  if (typeof model.state.density === 'number') found.push({ path: 'state.density', label: 'Starting cells per node', value: model.state.density, min: 0 });
  model.state.nodes?.regions?.forEach((region, i, all) => { if (typeof region.density === 'number') found.push({ path: `state.nodes.regions[${i}].density`, label: `Starting cells per node${all.length > 1 ? `, region ${i + 1}` : ''}`, value: region.density, min: 0 }); });
  return [...found.filter((item) => !item.advanced), ...found.filter((item) => item.advanced)];
}

/** `count` values from `low` to `high`, in equal steps or by equal factors. */
export function spread(low, high, count, { integer = false, log = false } = {}) {
  const share = Array.from({ length: count }, (_, i) => i / Math.max(1, count - 1));
  const values = share.map((s) => (log ? low * (high / low) ** s : low + (high - low) * s));
  return [...new Set(values.map((v) => (integer ? Math.round(v) : Number(v.toPrecision(4)))))];
}

/** The first suggestion for the range of a variable: around its present value. */
function around({ value, min, max }) {
  const wide = value ? Number((2.5 * value).toPrecision(2)) : 1;
  return { from: min < 0 && value >= 0 ? 0 : min ?? 0, to: max === undefined || max === null ? wide : Math.min(max, value ? wide : max), count: 6, log: false };
}

/** “rule: parameter” as “parameter · rule”: a long name of a rule must not hide which parameter it is. */
const parameterFirst = (label) => { const at = label.lastIndexOf(': '); return at < 0 ? label : `${label.slice(at + 2)} · ${label.slice(0, at)}`; };

function Axis({ label, options, axis, onChange }) {
  const set = (changes) => onChange({ ...axis, ...changes });
  return html`<div class="sweep-axis">
    <${Field} label=${label}><${Select} value=${axis.path} options=${options.map(({ path, label: text }) => ({ value: path, label: parameterFirst(text) }))} onChange=${(path) => set({ path, ...around(options.find((item) => item.path === path)) })} /><//>
    <div class="cols-3"><${Field} label="From"><${NumberField} value=${axis.from} onChange=${(from) => set({ from, log: axis.log && from > 0 })} /><//>
      <${Field} label="To"><${NumberField} value=${axis.to} onChange=${(to) => set({ to })} /><//>
      <${Field} label="Values"><${NumberField} value=${axis.count} integer min=${2} max=${40} onChange=${(count) => set({ count })} /><//></div>
    <${Switch} checked=${axis.log} disabled=${!(axis.from > 0 && axis.to > 0)} onChange=${(log) => set({ log })} label="Logarithmic steps" help="Such as 0.001, 0.01, 0.1. “From” must be above 0." /></div>`;
}

const duration = (seconds) => (seconds < 90 ? `${Math.round(seconds)} s` : seconds < 5400 ? `${Math.round(seconds / 60)} min` : `${(seconds / 3600).toFixed(1)} h`);

/** Changes the number of cells or their type, so that the number of cells is worth measuring. */
const usualMeasure = () => (info.value.operators.some(({ kind }) => kind === 'birth_death' || kind === 'phenotype_switch') || !info.value.measures.some(({ name }) => name === 'alignment') ? 'cells' : 'alignment');

export function SweepDialog({ onClose }) {
  const options = useMemo(() => variables(doc.value.model, catalogue.value.rules, doc.value.studio.species), []);
  const describe = (axis) => ({ path: axis.path, log: axis.log, label: options.find((item) => item.path === axis.path).label, values: spread(axis.from, axis.to, axis.count, { log: axis.log, integer: options.find((item) => item.path === axis.path).integer }) });
  const [first, setFirst] = useState(() => options[0] && { path: options[0].path, ...around(options[0]) }), [second, setSecond] = useState(null);
  const [seeds, setSeeds] = useState(5), [steps, setSteps] = useState(100), [measure, setMeasure] = useState(usualMeasure);
  const [range, setRange] = useState('interval'), [single, setSingle] = useState(true), [hovered, hover] = useState(null);
  useEffect(() => { window.studioPrepare?.(); }, []);   // the browser version starts a worker for the runs
  const [chosen, choose] = useState(null), [error, setError] = useState(null), figure = useRef(null);
  const now = job.value, busy = now?.state === 'running', known = now?.measures.filter(({ name }) => !name.startsWith('trait_sd')) ?? [];
  useEffect(() => { if (known.length && !known.some(({ name }) => name === measure)) setMeasure(known[0].name); }, [now?.id]);
  if (!options.length && !now) return html`<${Dialog} title="Compare parameter values" onClose=${onClose}><${Empty} icon="sliders-horizontal" title="This model has no numbers to vary"><p>Add a rule with a parameter first.</p><//><//>`;
  const axes = first ? [first, second].filter(Boolean).map(describe) : [], runs = axes.reduce((n, axis) => n * axis.values.length, seeds);
  const run = async () => { setError(null); choose(null); try { await startSweep(axes, { seeds, steps }); } catch (exc) { setError(exc.message); } };
  const results = now ? groups(now.rows, measure, range) : [], title = known.find(({ name }) => name === measure)?.label ?? measure, [at, point] = [hovered ?? chosen, chosen].map((key) => results.find((group) => group.key === key));
  const left = busy && now.done > 3 ? (now.seconds / now.done) * (now.total - now.done) : 0, engines = [...new Set((now?.rows ?? []).map((row) => row.backend).filter(Boolean))];
  const use = () => { useValues(now.axes, point.values); toast(now.axes.map((axis, i) => `${axis.label} = ${formatNumber(point.values[i])}`).join(', ')); onClose(); };
  const picture = () => {
    const svg = figure.current.querySelector('svg').cloneNode(true), style = getComputedStyle(document.documentElement);
    svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    svg.insertAdjacentHTML('afterbegin', '<style>text{font:11px sans-serif;fill:var(--ink-3)}.title{fill:var(--ink-2);font-weight:500}</style>');
    saveBlob(new Blob([new XMLSerializer().serializeToString(svg).replace(/var\((--[\w-]+)\)/g, (_, name) => style.getPropertyValue(name).trim())], { type: 'image/svg+xml' }), 'comparison.svg');
  };
  return html`<${Dialog} title="Compare parameter values" width=${940} onClose=${onClose}><div class="sweep-grid">
    <div class="sweep-form">${first && html`
      <${Axis} label="Parameter" options=${options} axis=${first} onChange=${setFirst} />
      ${second ? html`<${Axis} label="Second parameter" options=${options.filter((item) => item.path !== first.path)} axis=${second} onChange=${setSecond} />
        <${Button} kind="ghost" size="small" icon="x" onClick=${() => setSecond(null)}>Only one parameter<//>`
        : options.length > 1 && html`<${Button} size="small" icon="plus" onClick=${() => { const other = options.find((item) => item.path !== first.path); setSecond({ path: other.path, ...around(other) }); }}>Vary a second parameter<//>`}
      <div class="cols-3"><${Field} label="Steps" help="Measured at the end of each run"><${NumberField} value=${steps} integer min=${1} max=${100000} onChange=${setSteps} /><//>
        <${Field} label="Repeats" help="Runs with different seeds: their spread shows chance"><${NumberField} value=${seeds} integer min=${1} max=${100} onChange=${setSeeds} /><//></div>
      ${busy ? html`<${Button} icon="square" onClick=${stopSweep}>Stop<//>` : html`<${Button} kind="primary" icon="play" onClick=${run} disabled=${axes.some((axis) => axis.values.length < 2)}>Run ${runs} simulations<//>`}
      <p class="hint">Runs begin with the start of the model and go on when you close this window.</p>`}</div>
    <div class="sweep-result">
      <div class="sweep-head">${now && html`<${Select} aria-label="Measured at the end" value=${measure} options=${known.map((item) => ({ value: item.name, label: `${item.label || item.name} after ${now.steps} steps` }))} onChange=${setMeasure} class="grow" />
        <span class="hint num tap-tip" data-tip=${engines.length ? `Run by ${engines.join(' and ')}` : null}>${now.done} of ${now.total} runs${now.state === 'cancelled' ? ', stopped' : left > 5 ? `, ${duration(left)} left` : ''}</span>`}
        ${busy && html`<div class="progress"><i style=${{ width: `${(100 * now.done) / now.total}%` }}></i></div>`}
        ${(error || now?.error) && html`<${Note} level="error">${error || now.error}<//>`}
        ${now?.failed > 0 && !now.error && html`<${Note} level="warning">${now.failed} ${now.failed === 1 ? 'run' : 'runs'} failed: ${now.rows.find((row) => row.error)?.error}<//>`}
        ${results.length > 0 && now.axes.length === 1 && now.seeds > 1 && html`<div class="sweep-show"><${Segmented} label="What the band shows" value=${range} onChange=${setRange} options=${Object.entries(RANGES).map(([value, { label }]) => ({ value, label }))} />
          <${Switch} checked=${single} onChange=${setSingle} label="Single runs" /></div>`}</div>
      ${results.length ? html`<div ref=${figure} class="sweep-figure"><${SweepChart} job=${now} groups=${results} title=${title} chosen=${chosen} range=${RANGES[range].label} single=${single} onChoose=${choose} onHover=${hover} /></div>`
        : html`<${Empty} icon="chart-column" title=${busy ? 'Running…' : 'See what a parameter does'}><p>${second ? 'Two parameters give a phase diagram.' : 'Every value runs with several seeds: their spread shows chance.'}</p><//>`}
      ${results.length > 0 && html`<div class="sweep-foot">
        ${at ? html`<span class="num" data-tip=${at.results.length > 1 ? `Mean and ${RANGES[range].label.toLowerCase()} of ${at.results.length} runs` : null}>${now.axes.map((axis, i) => `${axis.label.split(': ').at(-1)} = ${formatNumber(at.values[i])}`).join(', ')}: <b>${formatNumber(at.mean)}</b>${at.results.length > 1 && ` ± ${formatNumber(at.half, 2)}`}</span>
          ${point && html`<${Button} size="small" kind="primary" icon="check" onClick=${use} disabled=${!canUse(now.axes)}>Use in the model<//>`}` : html`<span class="hint">Click a point to read or use it.</span>`}
        <span class="grow"></span><${Button} size="small" icon="image" tip="SVG" onClick=${picture}>Picture<//>
        <a class="btn small" href=${`/api/sweep/${now.id}.csv`} download data-tip="All runs (CSV)"><${Icon} name="download" size=${14} />Table</a></div>`}
    </div></div><//>`;
}
