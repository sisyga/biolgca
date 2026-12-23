// Settings of the brush in hand: what it paints, how much and how wide.
import { html, useEffect } from '../../lib.js';
import { doc, info, frame, past, ui } from '../../store.js';
import { Button, NumberField, Segmented, Select, Switch, formatNumber, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { active, brush, keeper, setBrush } from './state.js';
import { isVector, strokes, undoStroke } from './brush.js';
import { speciesOf } from './sensing.js';
import { startFromStage } from '../../setup/stage-start.js';

export const BIGGEST = 15;   // radius of the brush in node spacings

const TITLES = { cells: ['Paint cells', 'spray-can'], erase: ['Erase cells', 'eraser'], field: ['Paint a field', 'paintbrush'] };
const TEXTS = {
  start: 'Click or drag on the lattice. What you draw is the start of the model.',
  cells: 'Click or drag on the lattice to drop cells, also while the model runs.',
  erase: 'Drag over the lattice to take cells away, for example to make a wound.',
  field: 'Drag over the lattice to change the field there.',
};

/** Model and field that the value of the brush was made for: a new field starts with its own largest value. */
let suited = null;
const roundly = (value) => Number(value.toPrecision(2));

/** Buttons for the types of cells, with their colours. */
function Species({ value, onChange, all, names }) {
  const options = [...(all ? [{ value: null, name: 'All' }] : []), ...names.map((item, i) => ({ value: i, ...item }))];
  return html`<div class="species-pick" role="group" aria-label="Cell type">${options.map((item) => html`<button key=${String(item.value)} type="button" aria-pressed=${item.value === value} onClick=${() => onChange(item.value)}>
    ${item.color && html`<i class="dot" style=${{ background: item.color }}></i>`}${item.name}</button>`)}</div>`;
}

/** A setting in the strip: a word and its control side by side. */
const Setting = ({ label, tip, children }) => html`<div class="setting"><span class="name" data-tip=${tip}>${label}</span>${children}</div>`;

function CellSettings({ lattice, names }) {
  const { species, channels, amount } = brush.value, room = lattice.volume_exclusion;
  const places = [{ value: 'all', label: 'Any', tip: 'Cells land in any channel' }, { value: 'velocity', label: 'Moving', tip: 'Cells land in moving channels and set off in random directions' }, { value: 'rest', label: 'Resting', tip: lattice.restchannels ? 'Cells land in the rest channels and stay until a rule moves them' : 'This lattice has no rest channels', disabled: !lattice.restchannels }];
  return html`${lattice.n_species > 1 && html`<${Species} names=${names} value=${Math.min(species, lattice.n_species - 1)} onChange=${(value) => setBrush({ species: value })} />`}
    <${Setting} label="Cells per node" tip=${`${room ? 'Every channel holds one cell of a type: a node takes as many as it has room for' : 'So many new cells at every node that the brush touches'}. 0.2 puts a cell on one node in five.`}>
      <${NumberField} min=${0.01} max=${1000} value=${amount} aria-label="Cells per node" onChange=${(value) => setBrush({ amount: value })} /><//>
    <${Setting} label="Channels" tip="Where on their node the new cells sit"><${Segmented} label="Channels" value=${channels === 'rest' && !lattice.restchannels ? 'all' : channels} options=${places} onChange=${(value) => setBrush({ channels: value })} /><//>`;
}

function FieldSettings({ lattice }) {
  const { field, value, mode, soft, angle, strength } = brush.value, chosen = lattice.fields.find((item) => item.name === field), now = frame.value?.fields?.[field];
  useEffect(() => { if (!chosen && lattice.fields.length) setBrush({ field: lattice.fields[0].name }); }, [chosen, lattice]);
  const wanted = chosen && now && !isVector(field) ? `${doc.value?.model.description?.title}|${field}` : null;
  useEffect(() => { if (wanted && suited !== wanted) { suited = wanted; if (now.max > 0) setBrush({ value: roundly(now.max) }); } }, [wanted]);
  if (!chosen) return null;
  const range = now ? `The field “${field}” lies between ${formatNumber(now.min, 3)} and ${formatNumber(now.max, 3)} now` : 'The value that the brush paints';
  return html`${lattice.fields.length > 1 ? html`<${Select} class="field-pick" value=${field} options=${lattice.fields.map((item) => item.name)} onChange=${(name) => setBrush({ field: name })} aria-label="Field to paint" />` : html`<b>${field}</b>`}
    ${isVector(field) ? html`<${Segmented} label="Direction" value=${mode === 'angle' ? 'angle' : 'stroke'} onChange=${(next) => setBrush({ mode: next })} options=${[{ value: 'stroke', label: 'Along the stroke', tip: 'The arrows of the field point the way you drag' }, { value: 'angle', label: 'One direction', tip: 'The arrows point in the direction given here' }]} />
        ${mode === 'angle' && html`<${Setting} label="Angle (°)" tip="0 points right, 90 points up"><${NumberField} min=${-360} max=${360} value=${angle} aria-label="Angle in degrees" onChange=${(next) => setBrush({ angle: next })} /><//>`}
        <${Setting} label="Strength" tip="Length of the arrows"><${NumberField} value=${strength} aria-label="Strength" onChange=${(next) => setBrush({ strength: next })} /><//>`
      : html`<${Segmented} label="How to paint" value=${mode === 'add' ? 'add' : 'set'} onChange=${(next) => setBrush({ mode: next })} options=${[{ value: 'set', label: 'Set to', tip: 'The field takes this value' }, { value: 'add', label: 'Add', tip: 'This value is added to the field; a negative one lowers it' }]} />
        <span data-tip=${range}><${NumberField} value=${value} aria-label="Value" onChange=${(next) => setBrush({ value: next })} /></span>
        <${Setting} label="Soft edge" tip="Strongest in the middle, fading towards the rim"><${Switch} checked=${soft} onChange=${(next) => setBrush({ soft: next })} /><//>`}`;
}

export function BrushPanel() {
  const what = active.value, lattice = info.value;
  if (!TITLES[what] || !lattice) return null;
  const [title, icon] = TITLES[what], names = speciesOf(doc.value, lattice.n_species), { radius, eraseSpecies = null } = brush.value, last = strokes.value.at(-1);
  return html`<section class=${`tool-panel brush over ${what}`} aria-label=${title}>
      <${Icon} name=${icon} size=${16} /><h3>${title}</h3>
      ${what === 'cells' && html`<${CellSettings} lattice=${lattice} names=${names} />`}
      ${what === 'field' && html`<${FieldSettings} lattice=${lattice} />`}
      ${what === 'erase' && lattice.n_species > 1 && html`<${Species} all names=${names} value=${eraseSpecies} onChange=${(value) => setBrush({ eraseSpecies: value })} />`}
      <${Setting} label="Brush" tip="Radius of the brush in nodes. The keys [ and ] change it, too."><input type="range" min="0" max=${BIGGEST} step="0.5" value=${radius} aria-label="Radius of the brush in nodes" style=${{ '--fill': `${(100 * radius) / BIGGEST}%` }}
        onInput=${(event) => setBrush({ radius: Number(event.target.value) })} /><b class="num size">${radius}</b><//>
      <span class="ends">${!keeper.value && html`<${Button} kind="ghost" size="small" icon="pin" disabled=${!last} tip="Make this the start: what the view shows now becomes the start of the model" onClick=${() => startFromStage().catch((error) => toast(error.message, { level: 'error' }))} />
        <${Button} kind="ghost" size="small" icon="undo-2" disabled=${!last} tip=${last ? `Take the last stroke back: the model returns to step ${last.step}, as it was before` : 'Take the last stroke back'} onClick=${undoStroke} />`}
        <${Button} kind="ghost" size="small" icon="x" tip="Put the brush away (Esc)" onClick=${() => { active.value = 'pointer'; }} /></span></section>
    ${!strokes.value.length && !(ui.value.drawing && past.value.length > ui.value.drawing.since) && html`<div class="tool-hint over" role="status">${lattice.dims.length === 3 && what !== 'erase' ? 'The brush paints on the cut: move the cut to reach the other nodes.' : TEXTS[keeper.value && what !== 'erase' ? 'start' : what]}</div>`}`;
}
