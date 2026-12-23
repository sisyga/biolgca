// A probability: one number, one per cell type, a trait of every cell, or a response to the surroundings
// (the forms of lgca/switching.py), with a drawing of the response whose threshold can be dragged.
import { html, useState, useRef, useEffect } from '../../lib.js';
import { catalogue, doc, frame, info, fieldNames } from '../../store.js';
import { want } from '../../connection.js';
import { Select, Segmented, Button, Field, Help, Menu, formatNumber } from '../../ui.js';
import { labelOf, nSpecies, hasIdentity, isUnset } from '../facts.js';
import { NumberSlider, SpeciesName, TraitSelect, Heading, ModeSelect, ChoiceEditor, FieldEditor, SpeciesListEditor, BooleanEditor } from './basic.js';

const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
/** `default`, `constant`, `species`, `trait` or `responds`. */
export function kindOf(value) {
  if (isUnset(value)) return 'default';
  if (typeof value === 'number') return 'constant';
  if (typeof value === 'string') return 'trait';
  if (Array.isArray(value)) return 'species';
  if (value.hill?.length || value.cues?.length) return 'responds';
  return typeof value.max === 'string' ? 'trait' : 'constant';
}
export const formOf = (value) => (value.hill ? 'hill' : 'rate' in value ? 'boltzmann' : 'tanh');
export const cuesOf = (value) => value.hill || value.cues || [];

const FORMS = [
  { value: 'tanh', label: 'Switch', tip: 'Changes from low to high around a threshold: p = max · (1 + tanh(κ (cue − θ))) / 2' },
  { value: 'hill', label: 'Saturating', tip: 'Rises and levels off, as uptake of a nutrient does: p = max · cueⁿ / (Kⁿ + cueⁿ)' },
  { value: 'boltzmann', label: 'Exponential', tip: 'Every unit of the cue multiplies the odds: w = rate · exp(β · cue), p = w / (1 + w)' },
];
const CUES = [
  { name: 'density', title: 'Crowding here', unit: 'crowding, 1: the node is full', parameters: [{ name: 'scope', label: 'Counted over', type: 'choice', default: 'node', options: [{ value: 'node', label: 'this node' }, { value: 'neighbourhood', label: 'node and neighbours' }] }] },
  { name: 'field', title: 'Value of a field', parameters: [{ name: 'field', label: 'Field', type: 'field', required: true }] },
  { name: 'gradient', title: 'Steepness of a field', parameters: [{ name: 'field', label: 'Field', type: 'field', required: true }] },
  { name: 'flux', title: 'How aligned cells are', unit: '0 mixed, 1 all in one direction', parameters: [{ name: 'scope', label: 'Counted over', type: 'choice', default: 'node', options: [{ value: 'node', label: 'this node' }, { value: 'neighbourhood', label: 'node and neighbours' }] }] },
  { name: 'trait', title: 'A trait of the cell', parameters: [{ name: 'trait', label: 'Trait', type: 'trait', required: true }] },
];
const cueKinds = () => {
  const given = catalogue.value?.switch_cues || [], known = CUES.map((cue) => ({ ...cue, ...pick(given.find((item) => item.name === cue.name)) }));
  return [...known, ...given.filter((item) => !CUES.some((cue) => cue.name === item.name))].filter((cue) => cue.name !== 'trait' || hasIdentity());
};
const pick = (given) => (given ? { title: given.title, summary: given.summary, ...(given.unit ? { unit: given.unit } : {}), ...(given.parameters?.length ? { parameters: given.parameters } : {}) } : {});
const cueTitle = (cue) => {
  const kind = cueKinds().find((item) => item.name === cue.name)?.title || cue.name;
  return cue.field ? `${cue.name === 'gradient' ? 'slope of ' : ''}${cue.field}` : cue.trait || kind;
};

/** A probability in a few words, for tables. */
export function probabilityText(value) {
  switch (kindOf(value)) {
    case 'default': return '–';
    case 'constant': return formatNumber(typeof value === 'number' ? value : value.max, 3);
    case 'species': return value.map((item) => probabilityText(item)).join(' / ');
    case 'trait': return typeof value === 'string' ? value : value.max;
    default: {
      const cues = cuesOf(value), rises = (cue) => { const k = cue.kappa ?? cue.beta ?? cue.n ?? 1; return typeof k !== 'number' || k > 0; };
      return `${formOf(value) === 'boltzmann' ? '' : `≤ ${formatNumber(value.max ?? 1, 3)} `}${cues.map((cue) => `${rises(cue) ? '↑' : '↓'} ${cueTitle(cue).toLowerCase()}`).join(', ')}`;
    }
  }
}

/** The same response in another form: the probability and its slope at the threshold stay as they were. */
export function convert(value, form) {
  const from = formOf(value), cues = cuesOf(value);
  if (from === form) return value;
  const num = (x, other) => (typeof x === 'number' ? x : other), tidy = (x) => Number(x.toPrecision(3)), max = from === 'boltzmann' ? null : value.max ?? 1;
  const plain = ({ name, kappa, theta, beta, K, n, ...parameters }) => { void kappa; void theta; void beta; void K; void n; return { name, ...parameters }; };
  // every cue as a switch: threshold, and slope of log p there
  let top = max;
  const shapes = cues.map((cue, index) => {
    if (from === 'tanh') return { threshold: num(cue.theta, 0.5), steep: num(cue.kappa, 5) || 1 };
    if (from === 'hill') return { threshold: num(cue.K, 0.5), steep: num(cue.n, 1) / (2 * num(cue.K, 0.5)) };
    const beta = num(cue.beta, 1) || 1, [low, high] = rangeOfCue(cue), peak = responseAt(value, index, beta > 0 ? high : low);
    top = Math.max(top ?? 0, peak > 0.5 ? 1 : tidy(peak));
    const half = top / 2, threshold = (Math.log(half / (1 - half)) - Math.log(Math.max(value.rate, 1e-300))) / beta;
    return { threshold: Math.max(low, Math.min(high, threshold)), steep: beta * (1 - half) };
  });
  const share = (name, extra) => shapes.map((shape, i) => ({ ...plain(cues[i]), ...extra(shape) }));
  if (form === 'tanh') return { max: top, cues: share('cues', (s) => ({ kappa: tidy(s.steep), theta: tidy(s.threshold) })) };
  if (form === 'hill') return { max: top, hill: share('hill', (s) => { const K = Math.max(tidy(s.threshold), 0.01); return { K, n: tidy(Math.max(-8, Math.min(8, 2 * s.steep * K))) || 1 }; }) };
  const half = Math.min(num(top, 1), 1) / 2, betas = shapes.map((s) => s.steep / (1 - half));
  const odds = Math.log(Math.max(half, 1e-9) / (1 - half)) - shapes.reduce((sum, s, i) => sum + betas[i] * s.threshold, 0);
  return { rate: tidy(Math.exp(odds)), cues: share('cues', (s) => ({ beta: tidy(s.steep / (1 - half)) })) };
}

const number = (x, other) => (typeof x === 'number' ? x : other);
/** The response along cue `index` at value `c`, the other cues at their threshold (or, saturating, met). */
export function responseAt(value, index, c) {
  const form = formOf(value), cue = cuesOf(value)[index], max = number(value.max, 1);
  if (form === 'tanh') return (max * (1 + Math.tanh(number(cue.kappa, 1) * (c - number(cue.theta, 0))))) / 2;
  if (form === 'hill') {
    const n = number(cue.n, 1), K = number(cue.K, 0.5);
    if (c <= 0) return n > 0 ? 0 : max;
    return max / (1 + (K / c) ** n);
  }
  const odds = Math.log(Math.max(value.rate ?? 1, 1e-300)) + number(cue.beta, 1) * c;
  return 1 / (1 + Math.exp(-odds));
}

/** What a cue may be here: the range of the axis. */
function rangeOfCue(cue) {
  const state = doc.value.model.state;
  if (cue.name === 'density') return [0, state.volume_exclusion ? Math.max(1, state.capacity ? 1.25 : state.n_species > 1 ? 1.5 : 1) : 1.5];
  if (cue.name === 'flux') return [0, 1];
  if (cue.name === 'field' || cue.name === 'gradient') {
    const seen = cue.name === 'field' ? frame.peek()?.fields?.[cue.field] : null, start = state.fields?.[cue.field];
    if (seen && seen.max > seen.min) return [Math.min(0, seen.min), seen.max];
    const tops = typeof start === 'number' ? [start * 1.5] : [start?.value, start?.high, start?.from, start?.to, (start?.base ?? 0) + (start?.height ?? NaN), start?.mean && start.mean * 1.3].filter(Number.isFinite);
    const top = Math.max(...tops, 0) || 1;
    return [0, cue.name === 'gradient' ? top / 5 : top];
  }
  return [0, 1];
}

/** How many nodes have which value of the cue now: bars `{x, width, height}` in units of the cue, or null. */
function countNodes(cue, [low, high]) {
  const shot = frame.peek();
  if (!shot) return null;
  let width = (high - low) / 24, first = low;
  const bins = new Map(), add = (x) => { const i = Math.round((x - first) / width); bins.set(i, (bins.get(i) || 0) + 1); };
  if (cue.name === 'density' && shot.counts && cue.scope !== 'neighbourhood') {
    const [S, K] = shot.shape.slice(-2), size = S * K, capacity = info.peek()?.capacity ?? K, sensed = isUnset(cue.sensed_species) ? null : [].concat(cue.sensed_species);
    first = 0; width = Math.max(1, Math.ceil((capacity * (high - low)) / 24)) / capacity;  // whole numbers of cells
    for (let node = 0; node < shot.counts.length; node += size) {
      let sum = 0;
      for (let i = 0; i < size; i += 1) if (!sensed || sensed.includes(Math.floor(i / K))) sum += shot.counts[node + i];
      add(sum / capacity);
    }
  } else if (cue.name === 'field' && shot.fields?.[cue.field]) for (const x of shot.fields[cue.field].data) add(x);
  else return null;
  const top = Math.max(...bins.values());
  return [...bins].map(([i, count]) => ({ x: first + i * width, width, height: count / top }));
}

const W = 296, H = 136, LEFT = 34, RIGHT = 10, TOP = 22, BOTTOM = 22;

/** The curve of the response along one cue. The round handle sets the threshold, the square one the maximum
 *  (unless `fixed`). */
export function ResponseCurve({ value, index, onChange, fixed, label }) {
  const cue = cuesOf(value)[index], form = formOf(value);
  const svg = useRef(null), drag = useRef(null), [bars, setBars] = useState(null);
  const threshold = form === 'tanh' ? cue.theta : form === 'hill' ? cue.K : null;
  const natural = rangeOfCue(cue);
  const wanted = typeof threshold === 'number' ? [Math.min(natural[0], threshold * 1.25), Math.max(natural[1], threshold * 1.25)] : natural;
  const [low, high] = drag.current?.range || wanted, range = `${low} ${high}`;
  const max = form === 'boltzmann' ? 1 : number(value.max, 1);
  const peak = Math.max(...Array.from({ length: 41 }, (_, i) => responseAt(value, index, low + ((high - low) * i) / 40)));
  const natTop = form === 'boltzmann' ? (peak > 0.5 ? 1 : Math.max(peak * 1.25, 0.01)) : Math.min(1, Math.max(max * 1.2, 0.01));
  const top = drag.current?.top || natTop;
  const X = (c) => LEFT + ((c - low) / (high - low)) * (W - LEFT - RIGHT), Y = (p) => H - BOTTOM - (p / top) * (H - TOP - BOTTOM);
  useEffect(() => {
    if (cue.name === 'field' && cue.field) want(`curve:${cue.field}`, { fields: [cue.field] });
    const look = () => setBars(countNodes(cue, [low, high]));
    look(); const timer = setInterval(look, 700);
    return () => { clearInterval(timer); if (cue.name === 'field' && cue.field) want(`curve:${cue.field}`, null); };
  }, [cue.name, cue.field, cue.scope, JSON.stringify(cue.sensed_species), range]);
  const points = Array.from({ length: 121 }, (_, i) => { const c = low + ((high - low) * i) / 120; return `${X(c).toFixed(1)} ${Y(responseAt(value, index, c)).toFixed(1)}`; });
  const tidy = (x) => Number(x.toPrecision(x < 0.1 ? 2 : 3));
  const setThreshold = (x, live) => onChange(editCue(value, index, { [form === 'hill' ? 'K' : 'theta']: tidy(form === 'hill' ? Math.max(x, 0.001) : x) }), live);
  const setMax = (p, live) => onChange({ ...value, max: tidy(Math.max(0, Math.min(1, p))) }, live);
  const setRate = (p, live) => onChange({ ...value, rate: tidy(Math.min(p, 0.98) / (1 - Math.min(p, 0.98))) }, live);
  const place = (event) => {
    const box = svg.current.getBoundingClientRect(), x = ((event.clientX - box.left) / box.width) * W, y = ((event.clientY - box.top) / box.height) * H;
    return { c: Math.max(low, Math.min(high, low + ((x - LEFT) / (W - LEFT - RIGHT)) * (high - low))), p: Math.max(0, Math.min(top, ((H - BOTTOM - y) / (H - TOP - BOTTOM)) * top)) };
  };
  const apply = (event, live) => { const { c, p } = place(event); ({ threshold: () => setThreshold(c, live), max: () => setMax(p, live), rate: () => setRate(p, live) })[drag.current.what](); };
  const grab = (what) => (event) => { event.preventDefault(); event.currentTarget.focus(); drag.current = { what, range: [low, high], top }; svg.current.setPointerCapture(event.pointerId); };
  const keys = (set, now, size) => (event) => { const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key]; if (by) { event.preventDefault(); set(now + by * size * (event.shiftKey ? 5 : 1), false); } };
  const title = cueKinds().find((item) => item.name === cue.name);
  const half = typeof threshold === 'number' ? responseAt(value, index, threshold) : 0, atZero = responseAt(value, index, Math.max(low, 0));
  return html`<div class="curve"><svg ref=${svg} viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${`Probability against ${cueTitle(cue)}`}
      onPointerMove=${(event) => { if (drag.current) apply(event, true); }} onPointerUp=${(event) => { if (drag.current) { apply(event, false); drag.current = null; } }}>
    ${bars?.map((bar) => { const from = Math.max(X(bar.x - bar.width / 2) + 0.5, LEFT), to = Math.min(X(bar.x + bar.width / 2) - 0.5, W - RIGHT), tall = bar.height * (H - TOP - BOTTOM) * 0.7; return to > from && html`<rect class="curve-bar" x=${from} width=${to - from} y=${H - BOTTOM - tall} height=${tall} />`; })}
    <text class="curve-text" x=${LEFT} y="11">${label || 'probability'}</text>
    <line class="curve-axis" x1=${LEFT} x2=${W - RIGHT} y1=${H - BOTTOM} y2=${H - BOTTOM} />
    <text class="curve-text" x=${LEFT - 5} y=${H - BOTTOM + 3} text-anchor="end">0</text>
    ${form !== 'boltzmann' && html`<line class="curve-guide" x1=${LEFT} x2=${W - RIGHT} y1=${Y(max)} y2=${Y(max)} /><text class="curve-text" x=${LEFT - 5} y=${Y(max) + 3} text-anchor="end">${typeof value.max === 'string' ? value.max.slice(0, 5) : formatNumber(max, 2)}</text>`}
    ${form === 'boltzmann' && html`<text class="curve-text" x=${LEFT - 5} y=${TOP + 3} text-anchor="end">${formatNumber(top, 2)}</text>`}
    ${[low, (low + high) / 2, high].map((tick, i) => html`<text class="curve-text" x=${X(tick)} y=${H - 7} text-anchor=${['start', 'middle', 'end'][i]}>${formatNumber(tick, 2)}</text>`)}
    <path class="curve-area" d=${`M${X(low)} ${Y(0)}L${points.join('L')}L${X(high)} ${Y(0)}Z`} /><path class="curve-line" d=${`M${points.join('L')}`} />
    ${typeof threshold === 'number' && html`<line class="curve-guide" x1=${X(threshold)} x2=${X(threshold)} y1=${Y(half)} y2=${H - BOTTOM} />
      <circle class="curve-handle across" cx=${X(threshold)} cy=${Y(half)} r="6" tabindex="0" role="slider" aria-label="Threshold" aria-valuenow=${threshold} data-tip="Drag: where half the maximum is reached"
        onPointerDown=${grab('threshold')} onKeyDown=${keys(setThreshold, threshold, (high - low) / 100)} />`}
    ${form !== 'boltzmann' && !fixed && typeof value.max !== 'string' && html`<rect class="curve-handle updown" x=${W - RIGHT - 11} y=${Y(max) - 5} width="10" height="10" rx="2" tabindex="0" role="slider" aria-label="Maximum" aria-valuenow=${max} data-tip="Drag: the highest probability"
        onPointerDown=${grab('max')} onKeyDown=${keys(setMax, max, 0.01)} />`}
    ${form === 'boltzmann' && low <= 0 && html`<rect class="curve-handle updown" x=${X(0) - 5} y=${Y(atZero) - 5} width="10" height="10" rx="2" tabindex="0" role="slider" aria-label="Rate" aria-valuenow=${value.rate} data-tip="Drag: the probability where the cue is 0"
        onPointerDown=${grab('rate')} onKeyDown=${keys(setRate, atZero, 0.01)} />`}
  </svg><p class="curve-caption"><span>${title?.unit || cueTitle(cue)}</span>${bars && html`<span class="curve-key" data-tip="How many nodes of the running model have this value now">nodes now</span>`}</p></div>`;
}

function editCue(value, index, changes) {
  const key = value.hill ? 'hill' : 'cues', list = value[key].map((cue, i) => {
    if (i !== index) return cue;
    const next = { ...cue, ...changes };
    for (const name of Object.keys(next)) if (next[name] === undefined) delete next[name];
    return next;
  });
  return { ...value, [key]: list };
}

function newCue(form, name) {
  const cue = { name };
  if (name === 'field' || name === 'gradient') cue.field = fieldNames.value.scalar[0] ?? '';
  if (name === 'trait') cue.trait = Object.keys(doc.value.model.state.traits || {})[0] ?? '';
  const [low, high] = rangeOfCue(cue), middle = Number(((low + high) / 2).toPrecision(2));
  const steep = Number((2.5 / (high - low)).toPrecision(2));
  return { ...cue, ...(form === 'hill' ? { K: middle || 0.5, n: 2 } : form === 'boltzmann' ? { beta: 2 * steep } : { kappa: 2 * steep, theta: middle }) };
}
const respond = (max) => ({ max: max > 0 ? max : 0.1, cues: [newCue('tanh', 'density')] });

/** The response to the surroundings: its form, its cues and the parameters of the chosen one. */
export function ResponseEditor({ value, onChange, rule }) {
  const [chosen, choose] = useState(0), form = formOf(value), cues = cuesOf(value), index = Math.min(chosen, cues.length - 1), cue = cues[index];
  const kinds = cueKinds(), kind = kinds.find((item) => item.name === cue.name) || { parameters: [] };
  const set = (changes, live) => onChange(editCue(value, index, changes), live);
  const key = value.hill ? 'hill' : 'cues';
  const [low, high] = rangeOfCue(cue), span = high - low;
  const parameters = [...kind.parameters, ...(['density', 'flux'].includes(cue.name) && nSpecies() > 1 && !kind.parameters.some((item) => item.name === 'sensed_species') ? [{ name: 'sensed_species', label: 'Counting', type: 'species_list' }] : [])]
    .filter((item) => !['kappa', 'theta', 'beta', 'K', 'n'].includes(item.name) && !(item.type === 'species_list' && nSpecies() < 2));
  const slider = (name, parameter) => (typeof cue[name] === 'string'
    ? html`<${Field} label=${`${parameter.label} (per cell)`}><${TraitSelect} value=${cue[name]} onChange=${(next) => set({ [name]: next })} /><//>`
    : html`<${NumberSlider} parameter=${{ type: 'number', name, ...parameter }} value=${cue[name]} onChange=${(next, live) => set({ [name]: next }, live)} />`);
  return html`<div class="response">
    <${Segmented} label="Shape of the response" value=${form} options=${FORMS} onChange=${(next) => onChange(convert(value, next))} />
    ${cues.length > 1 && html`<div class="cue-pills" role="group" aria-label="Cues">${cues.map((item, i) => html`<button type="button" class="rx-chip" aria-pressed=${i === index} onClick=${() => choose(i)}>${cueTitle(item)}</button>`)}</div>`}
    <div class="field"><span class="label">Responds to<${Help} text=${kind.summary} /></span><div class="row"><${Select} aria-label="Responds to" value=${cue.name} options=${kinds.map((item) => ({ value: item.name, label: item.title }))}
      onChange=${(name) => onChange({ ...value, [key]: cues.map((item, i) => (i === index ? newCue(form, name) : item)) })} />
      <${Menu} align="end" button=${({ toggle }) => html`<${Button} size="small" kind="ghost" icon="plus" tip="Respond to a second cue as well" onClick=${toggle} />`}
        items=${kinds.map((item) => ({ label: item.title, disabled: ['field', 'gradient'].includes(item.name) && !fieldNames.value.scalar.length, onClick: () => { onChange({ ...value, [key]: [...cues, newCue(form, item.name)] }); choose(cues.length); } }))} />
      ${cues.length > 1 && html`<${Button} size="small" kind="ghost" icon="trash-2" tip="Remove this cue" onClick=${() => { onChange({ ...value, [key]: cues.filter((_, i) => i !== index) }); choose(0); }} />`}</div></div>
    ${parameters.map((parameter) => { const Editor = { choice: ChoiceEditor, field: FieldEditor, species_list: SpeciesListEditor, species: SpeciesListEditor, boolean: BooleanEditor, trait: TraitField }[parameter.type]; return Editor && html`<${Editor} key=${parameter.name} parameter=${parameter} value=${cue[parameter.name]} onChange=${(next) => set({ [parameter.name]: next })} rule=${null} />`; })}
    <${ResponseCurve} value=${value} index=${index} onChange=${onChange} />
    ${form !== 'boltzmann' && (typeof value.max === 'string' ? html`<${Field} label="Highest probability (per cell)"><${TraitSelect} value=${value.max} onChange=${(next) => onChange({ ...value, max: next })} /><//>`
      : html`<${NumberSlider} parameter=${{ name: 'max', type: 'probability', label: 'Highest probability', min: 0, max: 1, default: 1 }} value=${value.max ?? 1} onChange=${(next, live) => onChange({ ...value, max: next }, live)} />`)}
    ${form === 'boltzmann' && html`<${NumberSlider} parameter=${{ name: 'rate', type: 'number', label: 'Rate', help: 'The odds of the switch where the cue is 0; about its probability while it is small.', min: 0.0001, max: 10, log: true, default: 0.05, limits: [0, null] }} value=${value.rate} onChange=${(next, live) => onChange({ ...value, rate: next }, live)} />`}
    ${form === 'tanh' && [slider('theta', { label: 'Threshold θ', help: 'The value of the cue at which half the highest probability is reached.', min: low, max: high, default: Number(((low + high) / 2).toPrecision(2)) }),
      slider('kappa', { label: 'Steepness κ', help: 'Positive: more likely where the cue is large. Negative: more likely where it is small.', min: -Number((20 / span).toPrecision(2)), max: Number((20 / span).toPrecision(2)), default: 5 })]}
    ${form === 'hill' && [slider('K', { label: 'Half at K', help: 'The value of the cue at which half the highest probability is reached.', min: Number((span / 100).toPrecision(1)), max: high, default: 0.5, limits: [0.000001, null] }),
      slider('n', { label: 'Steepness n', help: 'Positive: rises with the cue. Negative: falls, for example death that rises as oxygen runs out. Not 0.', min: -8, max: 8, step: 0.5, default: 1 })]}
    ${form === 'boltzmann' && slider('beta', { label: 'Strength β', help: 'Every unit of the cue multiplies the odds by exp(β).', min: -Number((10 / span).toPrecision(2)), max: Number((10 / span).toPrecision(2)), default: 2 })}
    ${cues.length > 1 && html`<p class="hint">${form === 'hill' ? 'The responses to all cues are multiplied: each can hold the event back.' : 'The cues add up before the response; the curve shows one of them with the others at their threshold.'}</p>`}
  </div>`;
}
const TraitField = ({ parameter, value, onChange }) => html`<${Field} label=${labelOf(parameter)}><${TraitSelect} value=${value} onChange=${onChange} /><//>`;

/** The editor of a probability parameter; `parameter.forms` says what it may be. */
export function ProbabilityEditor({ parameter, value, onChange, rule }) {
  const kind = kindOf(value), fallback = parameter.default ?? parameter.effective, shown = kind === 'default' ? fallback : value;
  const actual = kindOf(shown), constant = typeof shown === 'number' ? shown : isMap(shown) && typeof shown.max === 'number' ? shown.max : 0.1;
  const forms = parameter.forms || ['number', 'cues'], isNull = isUnset(shown);
  const options = [isNull && { value: null, label: 'not set' }, { value: 'constant', label: 'fixed' },
    (actual === 'species' || (forms.includes('species') && nSpecies() > 1 && !hasIdentity())) && { value: 'species', label: 'per cell type' },
    (actual === 'trait' || (forms.includes('trait') && hasIdentity())) && { value: 'trait', label: 'per cell (trait)' },
    forms.includes('cues') && { value: 'responds', label: 'responds to cues' }].filter(Boolean);
  const setMode = (mode) => {
    if (mode === actual || mode === null) return;
    const trait = Object.keys(doc.value.model.state.traits || {})[0] ?? '';
    if (mode === 'constant') onChange(constant);
    else if (mode === 'species') onChange(Array.from({ length: nSpecies() }, () => (isNull ? constant : structuredClone(shown))));
    else if (mode === 'trait') onChange(forms.includes('trait') ? trait : { max: trait });
    else onChange(respond(constant));
  };
  const picker = options.length > 1 && html`<div class="mode-row"><${ModeSelect} parameter=${parameter} value=${isNull ? null : actual} options=${options} onChange=${setMode} /></div>`;
  const slider = { ...parameter, type: 'probability', min: parameter.min ?? 0, max: parameter.max ?? 1, default: typeof fallback === 'number' ? fallback : undefined };
  if (actual === 'constant' || isNull) {
    return html`<div class=${`with-mode ${isNull ? '' : 'single'}`}>${isNull ? html`<${Heading} parameter=${parameter} />` : html`<${NumberSlider} parameter=${slider} value=${constant} onChange=${(next, live) => onChange(next, live)} />`}${picker}</div>`;
  }
  if (actual === 'species') {
    return html`<div class="with-mode"><${Heading} parameter=${parameter} />${shown.map((item, index) => (kindOf(item) === 'responds'
      ? html`<div class="nested" key=${index}><div class="row"><span class="grow"><${SpeciesName} index=${index} /></span><${Button} size="small" kind="ghost" onClick=${() => onChange(shown.map((old, i) => (i === index ? number(old.max, 0.1) : old)))}>Fixed<//></div>
          <${ResponseEditor} value=${item} rule=${rule} onChange=${(next, live) => onChange(shown.map((old, i) => (i === index ? next : old)), live)} /></div>`
      : html`<${NumberSlider} key=${index} parameter=${slider} value=${typeof item === 'number' ? item : item?.max ?? 0} help="" label=${html`<${SpeciesName} index=${index} />`} onChange=${(next, live) => onChange(shown.map((old, i) => (i === index ? next : old)), live)} />`))}${picker}</div>`;
  }
  if (actual === 'trait') {
    return html`<div class="with-mode"><${Heading} parameter=${parameter} /><${TraitSelect} value=${typeof shown === 'string' ? shown : shown.max} onChange=${(next) => onChange(typeof shown === 'string' ? next : { max: next })} />${picker}</div>`;
  }
  return html`<div class="with-mode"><${Heading} parameter=${parameter} />${picker}<${ResponseEditor} value=${shown} onChange=${onChange} rule=${rule} /></div>`;
}
