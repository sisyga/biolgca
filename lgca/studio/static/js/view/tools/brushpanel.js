// The settings of the brush in hand, in one strip: what it places, how much, which way and how wide. The view
// decides which of them there are (`medium`, state.js).
import { html, signal, useEffect, useRef } from '../../lib.js';
import { doc, info, past, ui } from '../../store.js';
import { Button, NumberField, formatNumber, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { active, brush, canvasField, keeper, medium, painting, radius, setBrush, setRadius, single } from './state.js';
import { amountInHand, headingInHand, speciesInHand, strokes, undoStroke, valueInHand, valueKey } from './brush.js';
import { speciesOf } from './sensing.js';
import { directionName } from './geometry.js';
import { near, scale, stage } from '../stage.js';
import { fitting, paper } from '../look.js';
import { sample, toHex } from '../colormaps.js';
import { channelColour } from '../renderer/renderer.js';
import { startFromStage } from '../../setup/stage-start.js';

export const BIGGEST = 15;   // radius of the brush in node spacings

/** Hints that were followed: each is shown until the first stroke in its view. */
const learned = signal(new Set());
export const learn = (what) => { if (!learned.peek().has(what)) learned.value = new Set([...learned.peek(), what]); };

function hint() {
  const { mode } = fitting.value, way = headingInHand() === 'stroke';
  if (active.value === 'erase') return medium.value === 'field' ? 'Drag to set the field to 0' : 'Drag to remove cells';
  if (medium.value === 'channels') return near.value ? (single.value ? 'Click a channel to fill or empty it' : 'Drag to fill channels') : 'Zoom in to draw single channels';
  if (medium.value === 'direction' || canvasField.value?.vector) return way ? 'Drag: the arrows follow your stroke' : 'Pick a direction, then drag';
  if (medium.value === 'number') return mode === 'species' ? 'Pick a type, then drag' : 'Drag to set the number of cells';
  return 'Drag to set the value';
}

function Types({ value, onChange, all }) {
  const names = speciesOf(doc.value, info.value.n_species), options = [...(all ? [{ value: null, name: 'All' }] : []), ...names.map((item, i) => ({ value: i, ...item }))];
  return html`<div class="species-pick" role="group" aria-label="Cell type">${options.map((item) => html`<button key=${String(item.value)} type="button" aria-pressed=${item.value === value} onClick=${() => onChange(item.value)}>
    ${item.color && html`<i class="dot" style=${{ background: item.color }}></i>`}${item.name}</button>`)}</div>`;
}

/** The colours of the legend along a slider from `min` to `max`. */
function ramp(min, max) {
  const shown = scale.value; if (shown?.type !== 'bar') return null;
  const [low, high] = shown.range, at = (i) => sample(shown.colours, Math.max(0, Math.min(1, (min + (i / 10) * (max - min) - low) / (high - low || 1))));
  return `linear-gradient(to right, ${Array.from({ length: 11 }, (_, i) => toHex(at(i))).join(', ')})`;
}
/** A name, a slider and its number. */
function Amount({ name, value, min = 0, max, step, coloured, number = {}, onChange }) {
  const colours = coloured ? ramp(min, max) : null, shown = Math.max(min, Math.min(max, value));
  return html`<label class="setting"><span class="name">${name}</span><input type="range" class=${colours ? 'ramp' : ''} min=${min} max=${max} step=${step} value=${shown} aria-label=${name}
      style=${{ '--fill': `${(100 * (shown - min)) / (max - min)}%`, ...(colours && { '--ramp': colours }) }} onInput=${(event) => onChange(Number(event.target.value))} />
    ${number ? html`<${NumberField} value=${value} aria-label=${name} ...${number} onChange=${onChange} />` : html`<b class="num size">${formatNumber(value)}</b>`}</label>`;
}

/** Arrows in the directions of the lattice, and one for the way of the pointer. */
function Heading() {
  const { c, dims, velocitychannels: v } = info.value, now = headingInHand(), key = medium.value === 'field' ? 'field' : fitting.value.mode;
  if (dims.length === 3) return null;
  const choose = (heading) => setBrush({ headings: { ...brush.value.headings, [key]: heading } });
  return html`<div class="headings" role="group" aria-label="Direction">
    ${c.slice(0, v).map((way, i) => { const angle = Math.atan2(way[1] ?? 0, way[0]); return html`<button type="button" key=${i} aria-pressed=${now === i} aria-label=${directionName(way)} style=${dims.length === 2 ? { color: `rgb(${channelColour(way, paper.value).map(Math.round).join(',')})` } : {}} onClick=${() => choose(i)}>
      <span style=${{ transform: `rotate(${-angle}rad)` }}><${Icon} name="arrow-right" size=${16} /></span></button>`; })}
    <button type="button" class="along" aria-pressed=${now === 'stroke'} onClick=${() => choose('stroke')}><${Icon} name="spline" size=${15} />Follow</button></div>`;
}

function DrawSettings() {
  const { K, n_species, volume_exclusion } = info.value, what = medium.value, type = n_species > 1 && fitting.value.species === null && html`<${Types} value=${speciesInHand()} onChange=${(species) => setBrush({ species })} />`;
  if (what === 'field' && canvasField.value?.vector) return html`<${Heading} /><${Amount} name="Strength" max=${1} step=${0.05} value=${brush.value.strength} onChange=${(strength) => setBrush({ strength })} />`;
  if (what === 'field' || what === 'trait') {
    const value = valueInHand(), range = scale.value?.type === 'bar' ? scale.value.range : [0, 1], low = Math.min(0, range[0]), high = Math.max(range[1], value, low + 1e-9);
    return html`<${Amount} name="Value" coloured min=${low} max=${high} step=${(high - low) / 100} value=${value} onChange=${(next) => setBrush({ values: { ...brush.value.values, [valueKey()]: Number(next.toPrecision(3)) } })} />`;
  }
  if (what === 'channels') return type || null;
  const amount = amountInHand();
  return html`${type}${what === 'direction' && html`<${Heading} />`}
    <${Amount} name="Cells" coloured=${what === 'number'} max=${volume_exclusion ? K : Math.max(K, amount)} step=${1} number=${{ min: 0, max: volume_exclusion ? K : 1000 }} value=${amount} onChange=${(next) => setBrush({ amount: next })} />`;
}

/** The strip has a place of its own above the lattice: nothing of the lattice lies under it. */
export function BrushPanel() {
  const strip = useRef(null), open = painting.value && !!info.value;
  useEffect(() => {
    if (!strip.current) return undefined;
    const observer = new ResizeObserver(() => { if (strip.current) stage.element.style.setProperty('--strip', `${strip.current.offsetHeight + 12}px`); });
    observer.observe(strip.current); return () => observer.disconnect();
  }, [open]);
  if (!painting.value || !info.value || !medium.value) return null;
  const erasing = active.value === 'erase', last = strokes.value.at(-1), types = erasing && medium.value !== 'field' && info.value.n_species > 1 && fitting.value.species === null;
  if (strokes.value.length || (ui.value.drawing && past.value.length > ui.value.drawing.since)) queueMicrotask(() => learn(hintKey()));
  return html`<section class="tool-panel brush over" ref=${strip} aria-label=${erasing ? 'Eraser' : 'Brush'}>
      ${types && html`<${Types} all value=${brush.value.eraseSpecies} onChange=${(eraseSpecies) => setBrush({ eraseSpecies })} />`}
      ${!erasing && html`<${DrawSettings} />`}
      <${Amount} name="Size" max=${BIGGEST} step=${0.5} number=${null} value=${radius.value} onChange=${setRadius} />
      <span class="ends">${!keeper.value && html`<${Button} kind="ghost" size="small" icon="undo-2" disabled=${!last} tip=${last ? `Undo: back to step ${last.step}` : 'Undo'} onClick=${undoStroke} />
        <${Button} kind="ghost" size="small" icon="pin" disabled=${!last} tip="Use this as the start" onClick=${() => startFromStage().catch((error) => toast(error.message, { level: 'error' }))} />`}
        <${Button} kind="ghost" size="small" icon="x" tip="Close (Esc)" onClick=${() => { active.value = 'pointer'; }} /></span></section>
    ${!learned.value.has(hintKey()) && html`<div class="tool-hint over" role="status">${hint()}</div>`}`;
}
const hintKey = () => `${active.value}:${medium.value}`;
