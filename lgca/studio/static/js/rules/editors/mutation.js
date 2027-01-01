// Events that change traits (lgca/mutations.py): with some probability a daughter, or for `trait_switch` a
// living cell, changes some of its traits by random or fixed amounts.
import { html } from '../../lib.js';
import { Button, Select, NumberField, Field, Menu } from '../../ui.js';
import { traitNames } from '../../store.js';
import { Heading, TraitSelect } from './basic.js';
import { ProbabilityEditor } from './probability.js';

const isMap = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
/** The events of a parameter; short forms are written out. */
export function eventsOf(value) {
  if (!value) return [];
  return (Array.isArray(value) ? value : [value]).map((event) => {
    const full = 'traits' in event ? event : { traits: event };
    return { ...full, traits: Object.fromEntries(Object.entries(full.traits || {}).map(([name, effect]) => [name, isMap(effect) ? effect : { distribution: 'normal', scale: effect }])) };
  });
}
/** The kinds of random change; of each parameter its name, what it is called, a first value and the least one. */
export const DISTRIBUTIONS = {
  normal: { label: 'random, normal', parameters: [['scale', 'typical size', 0.1, 0]] },
  exponential: { label: 'random, exponential', parameters: [['scale', 'mean size', 0.1, 0]] },
  uniform: { label: 'random, uniform', parameters: [['low', 'from', -0.1], ['high', 'to', 0.1]] },
  lognormal: { label: 'random, lognormal', parameters: [['mean', 'log mean', 0], ['sigma', 'log sd', 0.1, 0]] },
  gamma: { label: 'random, gamma', parameters: [['shape', 'shape', 2, 0], ['scale', 'scale', 0.05, 0]] },
};
const OPERATIONS = [{ value: 'add', label: 'add' }, { value: 'subtract', label: 'subtract' }, { value: 'multiply', label: 'multiply by' }, { value: 'set', label: 'set to' }];
const KEPT = ['operation', 'bounds', 'at_bounds'];
const keep = (effect) => Object.fromEntries(Object.entries(effect).filter(([key]) => KEPT.includes(key)));

export function MutationEditor({ parameter, value, onChange, rule }) {
  const events = eventsOf(value), living = parameter.name === 'switch';
  const put = (next, live) => onChange(next.length > 1 ? next : next.length ? next[0] : undefined, live);
  const set = (index, changes, live) => put(events.map((event, i) => (i === index ? { ...event, ...changes } : event)), live);
  const free = (event) => traitNames.value.filter((name) => !(name in event.traits));
  const add = () => { const name = traitNames.value[0]; put([...events, { probability: living ? 0.01 : 0.1, traits: name ? { [name]: living ? { value: 1, operation: 'set' } : { distribution: 'normal', scale: 0.1 } } : {} }]); };
  return html`<div class="field"><${Heading} parameter=${parameter} />
    ${events.map((event, index) => html`<div class="nested" key=${index}>
      <div class="row"><strong class="grow">${living ? 'Event' : 'Mutation'}${events.length > 1 ? ` ${index + 1}` : ''}</strong><${Button} size="small" kind="ghost" icon="trash-2" tip="Remove" onClick=${() => put(events.filter((_, i) => i !== index))} /></div>
      <${ProbabilityEditor} rule=${rule} parameter=${{ name: 'probability', label: living ? 'Probability per cell and step' : 'Probability per daughter', type: 'probability', default: 1, max: 1 }} value=${event.probability ?? 1} onChange=${(next, live) => set(index, { probability: next ?? 1 }, live)} />
      ${Object.entries(event.traits).map(([name, effect]) => html`<${Effect} key=${name} name=${name} effect=${effect} free=${free(event)}
        onRename=${(next) => set(index, { traits: Object.fromEntries(Object.entries(event.traits).map(([key, item]) => [key === name ? next : key, item])) })}
        onChange=${(next) => set(index, { traits: next ? { ...event.traits, [name]: next } : Object.fromEntries(Object.entries(event.traits).filter(([key]) => key !== name)) })} />`)}
      ${free(event).length > 0 ? html`<${Menu} button=${({ toggle }) => html`<${Button} size="small" kind="ghost" icon="plus" onClick=${toggle}>Change a trait<//>`}
        items=${free(event).map((name) => ({ label: name, onClick: () => set(index, { traits: { ...event.traits, [name]: { distribution: 'normal', scale: 0.1 } } }) }))} />` : !traitNames.value.length && html`<${TraitSelect} />`}
      <${When} event=${event} onChange=${(when) => set(index, { when })} /></div>`)}
    <div><${Button} size="small" kind="ghost" icon="plus" disabled=${!traitNames.value.length} onClick=${add}>${events.length ? 'Add an event' : living ? 'Add an event' : 'Let daughters mutate'}<//></div>
    ${!traitNames.value.length && !events.length && html`<p class="hint">Cells have no traits to change yet. Add one in “Setup”.</p>`}</div>`;
}

function Effect({ name, effect, free, onChange, onRename }) {
  const fixed = 'value' in effect, kind = fixed ? 'value' : effect.function ? 'function' : effect.distribution, known = DISTRIBUTIONS[kind];
  const pick = (next) => onChange({ ...(next === 'value' ? { value: effect.operation === 'multiply' ? 1.1 : 1 } : { distribution: next, ...Object.fromEntries(DISTRIBUTIONS[next].parameters.map(([key, , start]) => [key, start])) }), ...keep(effect) });
  const [low = null, high = null] = effect.bounds || [];
  const bound = (next) => { const { bounds, ...rest } = effect; void bounds; onChange(next.some((x) => x !== null) ? { ...rest, bounds: next } : rest); };
  const options = [{ value: 'value', label: 'a fixed value' }, ...Object.entries(DISTRIBUTIONS).map(([key, item]) => ({ value: key, label: item.label })), ...(known || fixed ? [] : [{ value: kind, label: String(kind), disabled: true }])];
  return html`<div class="effect"><div class="row"><${Select} aria-label="Trait" value=${name} options=${[name, ...free]} onChange=${onRename} /><${Button} size="small" kind="ghost" icon="x" tip=${`Leave ${name} unchanged`} onClick=${() => onChange(null)} /></div>
    <div class="cols-2"><${Select} aria-label="How" value=${effect.operation || 'add'} options=${OPERATIONS} onChange=${(operation) => onChange({ ...effect, operation })} />
      <${Select} aria-label="Amount" value=${kind} options=${options} onChange=${pick} /></div>
    <div class="number-row">${fixed ? html`<${Field} label="value"><${NumberField} aria-label="Value" value=${effect.value} onChange=${(next) => onChange({ ...effect, value: next })} /><//>`
      : known && known.parameters.map(([key, label, start]) => html`<${Field} label=${label}><${NumberField} aria-label=${label} value=${effect[key] ?? start} onChange=${(next) => onChange({ ...effect, [key]: next })} /><//>`)}
      <${Field} label="at least"><${NumberField} nullable aria-label="Lowest value of the trait" placeholder="any" value=${low} onChange=${(next) => bound([next, high])} /><//>
      <${Field} label="at most"><${NumberField} nullable aria-label="Highest value of the trait" placeholder="any" value=${high} onChange=${(next) => bound([low, next])} /><//></div>
    ${effect.bounds && !fixed && html`<${Select} class="mini" aria-label="Beyond the limits" value=${effect.at_bounds || 'clip'} options=${[{ value: 'clip', label: 'stops at the limit' }, { value: 'redraw', label: 'beyond the limit: draw again' }]} onChange=${(next) => onChange({ ...effect, at_bounds: next })} />`}</div>`;
}

/** Limits an event to cells whose trait lies in a range. */
function When({ event, onChange }) {
  const [name, range] = Object.entries(event.when || {})[0] || [];
  if (!name) return traitNames.value.length ? html`<div><button type="button" class="link-button" onClick=${() => onChange({ [traitNames.value[0]]: 0 })}>Only cells with a certain trait…</button></div>` : null;
  const [low, high] = Array.isArray(range) ? range : [range, range];
  const put = (a, b) => onChange({ [name]: a === b && a !== null ? a : [a, b] });
  return html`<div class="effect"><div class="row"><span class="hint">only cells with</span><span class="grow"><${Select} aria-label="Trait" value=${name} options=${traitNames.value} onChange=${(next) => onChange({ [next]: range })} /></span><${Button} size="small" kind="ghost" icon="x" tip="All cells" onClick=${() => onChange(undefined)} /></div>
    <div class="number-row"><${Field} label="from"><${NumberField} nullable aria-label="From" placeholder="any" value=${low} onChange=${(next) => put(next, high)} /><//><${Field} label="to"><${NumberField} nullable aria-label="To" placeholder="any" value=${high} onChange=${(next) => put(low, next)} /><//></div></div>`;
}
