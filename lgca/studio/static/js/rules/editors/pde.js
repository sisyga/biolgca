// The parts of a field's equation (lgca/fields.py): what cells release and take up, what happens at the
// edge, the flow that carries the field, and registered reactions.
import { html } from '../../lib.js';
import { catalogue, doc, fieldNames, traitNames } from '../../store.js';
import { Button, Select, Segmented, Switch, NumberField, Field, Menu } from '../../ui.js';
import { nSpecies, hasIdentity, isUnset, dimensions } from '../facts.js';
import { Heading, NumberSlider, NumberEditor, SpeciesListEditor, ChannelsEditor, FieldEditor, JsonEditor } from './basic.js';

/** Release and uptake by the cells. */
export function PdeCellsEditor({ parameter, value, onChange }) {
  const terms = value || [];
  const put = (next, live) => onChange(next.length ? next : undefined, live);
  const set = (index, changes, live) => put(terms.map((term, i) => { if (i !== index) return term; const next = { ...term, ...changes }; for (const key of Object.keys(next)) if (next[key] === undefined) delete next[key]; return next; }), live);
  return html`<div class="field"><${Heading} parameter=${parameter} />
    ${terms.map((term, index) => {
      const kind = 'uptake' in term ? 'uptake' : 'production', rate = term[kind];
      return html`<div class="nested" key=${index}><div class="row"><span class="grow"><${Segmented} label="What the cells do" value=${kind} options=${[{ value: 'production', label: 'Release' }, { value: 'uptake', label: 'Take up' }]}
          onChange=${(next) => { const { production, uptake, saturation, n, ...rest } = term; void production; void uptake; void n; put(terms.map((item, i) => (i === index ? { ...rest, [next]: rate, ...(next === 'uptake' && saturation ? { saturation } : {}) } : item))); }} /></span>
          <${Button} size="small" kind="ghost" icon="trash-2" tip="Remove" onClick=${() => put(terms.filter((_, i) => i !== index))} /></div>
        <${NumberEditor} parameter=${{ name: kind, type: 'number', forms: hasIdentity() && traitNames.value.length ? ['number', 'trait'] : ['number'], limits: [0, null], label: kind === 'uptake' ? 'Uptake per cell' : 'Release per cell', help: kind === 'uptake' ? 'Every cell removes this fraction of the field at its node per step (or at most this amount, if uptake saturates).' : 'Every cell adds this amount to its node per step.', min: 0, max: 1, default: 0.1 }} value=${rate} onChange=${(next, live) => set(index, { [kind]: next }, live)} />
        ${nSpecies() > 1 && html`<${SpeciesListEditor} parameter=${{ name: 'species', label: 'By' }} value=${term.species} onChange=${(species) => set(index, { species })} />`}
        ${doc.value.model.state.restchannels > 0 && html`<${ChannelsEditor} parameter=${{ name: 'channels', label: 'Which cells', default: 'all' }} value=${term.channels} onChange=${(channels) => set(index, { channels: channels === 'all' ? undefined : channels })} />`}
        ${kind === 'uptake' && html`<${Switch} label="Uptake saturates" checked=${!isUnset(term.saturation)} help="Cells cannot take up more than a maximum, however much there is: rate · cⁿ / (Kⁿ + cⁿ)." onChange=${(on) => set(index, on ? { saturation: 0.5, n: 1 } : { saturation: undefined, n: undefined })} />`}
        ${kind === 'uptake' && !isUnset(term.saturation) && html`<${NumberSlider} parameter=${{ name: 'saturation', label: 'Half the maximum at K', type: 'number', min: 0.01, max: 2, default: 0.5, limits: [0.000001, null] }} value=${term.saturation} onChange=${(next, live) => set(index, { saturation: next }, live)} />
          <${NumberSlider} parameter=${{ name: 'n', label: 'Steepness n', type: 'number', min: 1, max: 6, step: 0.5, default: 1, limits: [1, null] }} value=${term.n ?? 1} onChange=${(next, live) => set(index, { n: next }, live)} />`}</div>`;
    })}
    <div class="row wrap"><${Button} size="small" icon="plus" onClick=${() => put([...terms, { production: 0.1 }])}>Cells release it<//><${Button} size="small" icon="plus" onClick=${() => put([...terms, { uptake: 0.1 }])}>Cells take it up<//></div></div>`;
}

const SIDES = [['x-', 'Left'], ['x+', 'Right'], ['y-', 'Bottom'], ['y+', 'Top'], ['z-', 'Front'], ['z+', 'Back']];
const conditionKind = (condition) => (condition && typeof condition === 'object' ? 'value' : 'no_flux');

/** What the field does at the edge of the lattice. */
export function PdeBoundaryEditor({ parameter, value, onChange }) {
  const { boundary, geometry } = doc.value.model.space;
  if (boundary === 'periodic') return html`<div class="field"><${Heading} parameter=${parameter} /><p class="hint">The lattice wraps around, and the field with it. For an edge, change the boundary of the lattice in “Setup”.</p></div>`;
  const perSide = value && typeof value === 'object' && !('value' in value), sides = SIDES.slice(0, 2 * dimensions());
  const mode = perSide ? 'sides' : conditionKind(value);
  const options = [{ value: 'no_flux', label: 'Closed: nothing crosses the edge' }, { value: 'value', label: 'Fixed value beyond the edge' }, ...(['lin', 'square', 'cubic'].includes(geometry) ? [{ value: 'sides', label: 'Different on every side' }] : [])];
  const number = (condition, set) => html`<${NumberField} aria-label="Value beyond the edge" min=${0} value=${condition.value} onChange=${(next) => set({ value: next })} />`;
  return html`<div class="field"><${Heading} parameter=${parameter} />
    <${Select} aria-label="At the edge" value=${mode} options=${options} onChange=${(next) => onChange(next === 'no_flux' ? undefined : next === 'value' ? { value: 1 } : { [sides[0][0]]: { value: 1 }, default: 'no_flux' })} />
    ${mode === 'value' && html`<${Field} label="Value beyond the edge" inline><span style="width:80px">${number(value, onChange)}</span><//>`}
    ${mode === 'sides' && html`<div class="sides">${sides.map(([side, name]) => { const condition = value[side] ?? value.default ?? 'no_flux', set = (next) => onChange({ ...value, [side]: next });
      return html`<span class="label">${name}</span><${Select} aria-label=${`${name} edge`} value=${conditionKind(condition)} options=${[{ value: 'no_flux', label: 'closed' }, { value: 'value', label: 'fixed value' }]} onChange=${(next) => set(next === 'value' ? { value: 1 } : 'no_flux')} />
        <span>${conditionKind(condition) === 'value' ? number(condition, set) : ''}</span>`; })}</div>`}</div>`;
}

/** A flow that carries the field: none, the same everywhere, or a direction field. */
export function AdvectionEditor({ parameter, value, onChange }) {
  const d = dimensions(), mode = isUnset(value) ? 'none' : typeof value === 'string' ? 'field' : 'constant', vectors = fieldNames.value.vector;
  const speed = mode === 'constant' ? Math.hypot(...value) : 0, angle = mode === 'constant' && d === 2 ? Math.round((Math.atan2(value[1], value[0]) * 180) / Math.PI) : 0;
  const polar = (v, a) => [Number((v * Math.cos((a * Math.PI) / 180)).toFixed(6)), Number((v * Math.sin((a * Math.PI) / 180)).toFixed(6))];
  return html`<div class="field"><${Heading} parameter=${parameter} />
    <${Select} aria-label="Flow" value=${mode} options=${[{ value: 'none', label: 'No flow' }, { value: 'constant', label: 'The same flow everywhere' }, { value: 'field', label: 'Along a direction field', disabled: !vectors.length }]}
      onChange=${(next) => onChange(next === 'none' ? undefined : next === 'field' ? vectors[0] : [0.5, ...Array(d - 1).fill(0)])} />
    ${mode === 'field' && html`<${Select} aria-label="Direction field" value=${value} options=${vectors} onChange=${(next) => onChange(next)} />`}
    ${mode === 'constant' && d === 2 && html`<${NumberSlider} parameter=${{ name: 'speed', label: 'Speed (nodes per step)', type: 'number', min: 0, max: 2, default: 0.5, limits: [0, null] }} value=${Number(speed.toPrecision(4))} onChange=${(next, live) => onChange(polar(Math.max(next, 1e-6), angle), live)} />
      <${NumberSlider} parameter=${{ name: 'angle', label: 'Direction (degrees)', type: 'number', min: -180, max: 180, step: 5, default: 0 }} value=${angle} onChange=${(next, live) => onChange(polar(speed, next), live)} />`}
    ${mode === 'constant' && d !== 2 && html`<div class="number-row">${value.map((x, axis) => html`<${Field} label=${'xyz'[axis]}><${NumberField} aria-label=${`Speed along ${'xyz'[axis]}`} value=${x} onChange=${(next) => onChange(value.map((old, i) => (i === axis ? next : old)))} /><//>`)}</div>`}</div>`;
}

/** Reactions registered in Python: chosen by name, with their parameters. */
export function ReactionsEditor({ parameter, value, onChange, rule }) {
  const known = catalogue.value?.reactions || [], entries = value || [], put = (next, live) => onChange(next.length ? next : undefined, live);
  if (!known.length && !entries.length) return html`<div class="field"><${Heading} parameter=${parameter} /><p class="hint">Reactions are written in Python with <code>@reaction</code>. None is registered.</p></div>`;
  return html`<div class="field"><${Heading} parameter=${parameter} />${entries.map((entry, index) => {
    const about = known.find((item) => item.name === entry.name), set = (name, next, live) => put(entries.map((old, i) => (i === index ? { ...old, [name]: next } : old)), live);
    return html`<div class="nested" key=${index}><div class="row"><strong class="grow">${about?.title || entry.name}</strong><${Button} size="small" kind="ghost" icon="trash-2" tip="Remove" onClick=${() => put(entries.filter((_, i) => i !== index))} /></div>
      ${(about?.parameters || []).map((item) => { const Editor = { field: FieldEditor, vector_field: FieldEditor, number: NumberEditor, integer: NumberEditor }[item.type] || JsonEditor;
        return html`<${Editor} key=${item.name} parameter=${item} rule=${rule} value=${entry[item.name]} onChange=${(next, live) => set(item.name, next, live)} />`; })}</div>`;
  })}
    ${known.length > 0 && html`<div><${Menu} button=${({ toggle }) => html`<${Button} size="small" icon="plus" onClick=${toggle}>Add a reaction<//>`} items=${known.map((item) => ({ label: item.title, description: item.summary, onClick: () => put([...entries, { name: item.name }]) }))} /></div>`}</div>`;
}
