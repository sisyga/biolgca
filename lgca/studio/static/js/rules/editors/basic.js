// Editors for plain parameters. All editors have the signature `{parameter, value, onChange, rule}`;
// `onChange(value, live)` gets `live = true` while a slider is still moving and `undefined` for "unset".
import { html, useState, useRef } from '../../lib.js';
import { doc, fieldNames, traitNames, edit, editRule } from '../../store.js';
import { Slider, Field, Select, Switch, Button, Help, formatNumber } from '../../ui.js';
import { labelOf, speciesList, nSpecies, hasIdentity, isUnset, velocities, dimensions } from '../facts.js';
import { addField, fieldStart } from '../actions.js';

export const SpeciesName = ({ index }) => {
  const species = doc.value.studio.species[index] || { name: `type ${index + 1}`, color: 'var(--ink-3)' };
  return html`<span class="species-name"><span class="dot" style=${{ background: species.color }}></span><span class="species-text">${species.name}</span></span>`;
};

const round = (value) => Number(value.toPrecision(6));
/** The range of a slider: that of the catalogue, or one around the value. */
export function rangeOf(parameter, value) {
  const base = Math.abs(typeof value === 'number' && value ? value : parameter.default || 1);
  const min = parameter.min ?? (parameter.log ? round(base / 1000) : typeof value === 'number' && value < 0 ? -round(base * 4) : 0);
  return { min, max: Number.isFinite(parameter.max) ? parameter.max : Math.max(round(base * 4), min + 1) };
}

/** One slider; a double click on its name goes back to the default. */
export function NumberSlider({ parameter, value, onChange, label, help }) {
  const implied = [parameter.default, parameter.effective].find((item) => typeof item === 'number'), shown = isUnset(value) ? implied : value, usual = parameter.usual ?? implied;
  const { min, max } = rangeOf({ ...parameter, default: usual }, shown), integer = parameter.type === 'integer', [least, most] = parameter.limits || [];
  const explained = [help ?? parameter.help, (help ?? parameter.help) && parameter.unit ? `Unit: ${parameter.unit}.` : ''].filter(Boolean).join(' ');
  return html`<${Slider} label=${label ?? labelOf(parameter)} help=${explained} value=${shown} min=${min} max=${max} step=${integer ? 1 : parameter.step} log=${parameter.log} integer=${integer}
    hardMin=${least ?? parameter.hard_min ?? (parameter.type === 'probability' ? 0 : -Infinity)} hardMax=${most ?? (parameter.type === 'probability' ? 1 : Infinity)}
    onInput=${(next) => onChange(next, true)} onChange=${(next) => onChange(next, false)}
    onReset=${usual === undefined ? undefined : () => onChange(usual, false)} resetTip=${usual === undefined ? undefined : `Double click: back to ${formatNumber(usual)}`} />`;
}

/** A number: one for all, or where the rule takes them, one per cell type, per cell (a trait) or per node (a field). */
export function NumberEditor({ parameter, value, onChange }) {
  const forms = parameter.forms || [], usual = parameter.default ?? parameter.effective;
  if (isUnset(value) && isUnset(usual)) {
    return html`<div class="field"><${Heading} parameter=${parameter} /><button type="button" class="link-button" onClick=${() => onChange(parameter.min ?? 0)}>Automatic. Set a value…</button></div>`;
  }
  const kind = Array.isArray(value) ? 'species' : typeof value === 'string' ? (forms.includes('field') ? 'field' : 'trait') : 'one';
  const first = kind === 'species' ? value.find((item) => typeof item === 'number') ?? 0 : typeof value === 'number' ? value : typeof usual === 'number' ? usual : 0;
  const offers = [{ value: 'one', label: 'fixed' },
    (kind === 'species' || (forms.includes('species') && nSpecies() > 1 && !hasIdentity())) && { value: 'species', label: 'per cell type' },
    (kind === 'trait' || (forms.includes('trait') && hasIdentity())) && { value: 'trait', label: 'per cell (trait)', disabled: !traitNames.value.length },
    (kind === 'field' || (forms.includes('field') && fieldNames.value.scalar.length)) && { value: 'field', label: 'per node (field)' }].filter(Boolean);
  const mode = offers.length > 1 && html`<${ModeSelect} parameter=${parameter} value=${kind} options=${offers} onChange=${(next) => onChange(
    next === 'species' ? Array(nSpecies()).fill(first) : next === 'trait' ? traitNames.value[0] : next === 'field' ? fieldNames.value.scalar[0] : first)} />`;
  const unset = parameter.nullable && isUnset(parameter.default) && !isUnset(value) && html`<button type="button" class="link-button" onClick=${() => onChange(undefined)}>Automatic</button>`;
  const body = kind === 'species' ? html`<${Heading} parameter=${parameter} />${value.map((item, index) => html`<${NumberSlider} key=${index} parameter=${parameter} value=${item} label=${html`<${SpeciesName} index=${index} />`} help=""
      onChange=${(next, live) => onChange(value.map((old, i) => (i === index ? next : old)), live)} />`)}`
    : kind === 'trait' ? html`<${Heading} parameter=${parameter} /><${TraitSelect} value=${value} onChange=${onChange} />`
      : kind === 'field' ? html`<${Heading} parameter=${parameter} /><${Select} aria-label=${labelOf(parameter)} value=${value} options=${fieldNames.value.scalar} onChange=${(next) => onChange(next)} />`
        : html`<${NumberSlider} parameter=${parameter} value=${value} onChange=${onChange} />`;
  if (!mode && !unset) return body;
  return html`<div class=${`with-mode ${kind === 'one' ? 'single' : ''}`}>${body}<div class="mode-row">${mode}${unset}</div></div>`;
}
/** How a value is given: a quiet select that looks like text. */
export const ModeSelect = ({ parameter, value, options, onChange }) => html`<${Select} class="mini" aria-label=${`How “${labelOf(parameter)}” is given`} value=${value} options=${options} onChange=${onChange} />`;

export const Heading = ({ parameter, children }) => html`<div class="label"><span>${labelOf(parameter)}</span><${Help} text=${parameter.help} />${children}</div>`;

export function BooleanEditor({ parameter, value, onChange }) {
  return html`<${Switch} label=${labelOf(parameter)} help=${parameter.help} checked=${!!(value ?? parameter.default)} onChange=${(next) => onChange(next)} />`;
}

export function ChoiceEditor({ parameter, value, onChange }) {
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}><${Select} aria-label=${labelOf(parameter)} value=${isUnset(value) ? parameter.default : value} options=${parameter.options || []} onChange=${(next) => onChange(next)} /><//>`;
}

export function SpeciesEditor({ parameter, value, onChange }) {
  const empty = parameter.required ? [] : [{ value: null, label: 'All cell types' }];
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}><${Select} aria-label=${labelOf(parameter)} value=${Array.isArray(value) && value.length === 1 ? value[0] : value ?? parameter.default ?? null}
    options=${[...empty, ...speciesList().map((species, index) => ({ value: index, label: species.name }))]} onChange=${(next) => onChange(next === null ? undefined : next)} /><//>`;
}

/** Any number of cell types; none chosen means all. */
export function SpeciesListEditor({ parameter, value, onChange }) {
  const chosen = isUnset(value) ? [] : [].concat(value);
  const toggle = (index) => { const next = chosen.includes(index) ? chosen.filter((item) => item !== index) : [...chosen, index].sort((a, b) => a - b); onChange(next.length && next.length < nSpecies() ? next : undefined); };
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}><div class="rx-chips" role="group" aria-label=${labelOf(parameter)}>
    ${speciesList().map((_, index) => html`<button type="button" class="rx-chip" aria-pressed=${!chosen.length || chosen.includes(index)} onClick=${() => (chosen.length ? toggle(index) : onChange([index]))}><${SpeciesName} index=${index} /></button>`)}
    ${!chosen.length && html`<span class="hint">all</span>`}</div><//>`;
}

export const CHANNELS = [{ value: 'all', label: 'All cells' }, { value: 'velocity', label: 'Moving cells' }, { value: 'rest', label: 'Resting cells' }];
export function ChannelsEditor({ parameter, value, onChange }) {
  const shown = value ?? parameter.default ?? 'all', list = Array.isArray(shown);
  const c = velocities(), rest = doc.value.model.state.restchannels, all = c.length + rest;
  const options = [...(parameter.options?.length ? parameter.options : CHANNELS).filter((option) => option.value !== 'rest' || rest > 0 || shown === 'rest'), { value: 'chosen', label: 'Chosen channels…' }];
  const toggle = (index) => { const next = shown.includes(index) ? shown.filter((item) => item !== index) : [...shown, index].sort((a, b) => a - b); if (next.length) onChange(next); };
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}>
    <${Select} aria-label=${labelOf(parameter)} value=${list ? 'chosen' : shown} options=${options} onChange=${(next) => onChange(next === 'chosen' ? Array.from({ length: all }, (_, i) => i) : next)} />
    ${list && html`<${ChannelPicker} chosen=${shown} c=${c} rest=${rest} toggle=${toggle} />`}<//>`;
}

/** The channels of a node, to click. */
function ChannelPicker({ chosen, c, rest, toggle }) {
  const flat = dimensions() < 3, dot = (index, x, y, label) => html`<g role="checkbox" tabindex="0" aria-checked=${chosen.includes(index)} aria-label=${label} class="rx-channel" onClick=${() => toggle(index)}
    onKeyDown=${(event) => { if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); toggle(index); } }}><line x1="60" y1="50" x2=${x} y2=${y} /><circle cx=${x} cy=${y} r="8.5" /></g>`;
  if (!flat) return html`<div class="rx-chips">${Array.from({ length: c.length + rest }, (_, i) => html`<button type="button" class="rx-chip num" aria-pressed=${chosen.includes(i)} onClick=${() => toggle(i)}>${i < c.length ? `(${c[i].map((x) => Math.round(x)).join(', ')})` : `rest ${i - c.length + 1}`}</button>`)}</div>`;
  return html`<svg class="channel-picker" viewBox="0 0 120 100">${c.map((vector, i) => dot(i, 60 + 38 * vector[0], 50 - 38 * (vector[1] || 0), `direction ${i + 1}`))}
    ${Array.from({ length: rest }, (_, i) => dot(c.length + i, 60 + (i - (rest - 1) / 2) * 18, 50, `rest channel ${i + 1}`))}</svg>`;
}

/** The name of a field, with a way to add one. */
export function FieldEditor({ parameter, value, onChange, rule }) {
  const vector = parameter.type === 'vector_field', names = vector ? fieldNames.value.vector : fieldNames.value.scalar;
  const shown = isUnset(value) ? parameter.default ?? null : value;
  const create = () => {
    if (!rule) { let made; edit('Add a field', (draft) => { made = addField(draft, fieldStart(null, vector)); }); onChange(made); return; }
    let made;  // the field and the parameter in one step of undo
    editRule(rule._id, 'Add a field', (_, draft) => { made = addField(draft, fieldStart(rule.name, vector)); }, { merge: `${rule._id}.${parameter.name}` });
    onChange(made);
  };
  const options = [...(parameter.required || shown ? [] : [{ value: null, label: 'None' }]), ...names.map((name) => ({ value: name, label: name })), ...(shown && !names.includes(shown) ? [{ value: shown, label: `${shown} (missing)` }] : []), { value: '+', label: vector ? 'New direction field…' : 'New field…' }];
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}><${Select} aria-label=${labelOf(parameter)} value=${shown} options=${options} onChange=${(next) => (next === '+' ? create() : onChange(next ?? undefined))} /><//>`;
}

export function TraitSelect({ value, onChange, none, label = 'Trait' }) {
  const names = traitNames.value, options = [...(none ? [{ value: null, label: none }] : []), ...names, ...(value && !names.includes(value) ? [{ value, label: `${value} (missing)` }] : [])];
  return options.length ? html`<${Select} aria-label=${label} value=${value ?? null} options=${options} onChange=${(next) => onChange(next ?? undefined)} />`
    : html`<p class="hint">The cells have no traits yet. Add one in “Setup”.</p>`;
}
export function TraitEditor({ parameter, value, onChange }) {
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}><${TraitSelect} label=${labelOf(parameter)} value=${value} onChange=${onChange} none=${parameter.required ? null : 'None: the same for every cell'} /><//>`;
}

/** Anything without an editor of its own, as JSON. */
export function JsonEditor({ parameter, value, onChange }) {
  const [draft, setDraft] = useState(null), box = useRef(null);
  const text = draft ?? (value === undefined ? '' : JSON.stringify(value, null, 1).replace(/\n\s*/g, ' '));
  let wrong = null;
  if (draft?.trim()) { try { JSON.parse(draft); } catch (error) { wrong = error.message; } }
  const commit = () => { if (draft === null || wrong) return; onChange(draft.trim() ? JSON.parse(draft) : undefined); setDraft(null); };
  return html`<${Field} label=${labelOf(parameter)} help=${parameter.help}>
    <textarea ref=${box} class="input mono" rows="2" spellcheck=${false} aria-label=${labelOf(parameter)} aria-invalid=${!!wrong} placeholder=${parameter.default === undefined ? 'JSON' : JSON.stringify(parameter.default)} value=${text}
      onInput=${(event) => setDraft(event.target.value)} onBlur=${commit}></textarea>
    ${wrong && html`<div class="row hint error-text"><span class="grow">Not valid yet: ${wrong}</span><${Button} size="small" kind="ghost" onClick=${() => setDraft(null)}>Discard<//></div>`}<//>`;
}


