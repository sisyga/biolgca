// The legend in the foot of the stage: what the colours mean, with a range that can be typed in.
import { html, useRef, useEffect, useState } from '../lib.js';
import { info, view } from '../store.js';
import { Popover, NumberField, Button, Segmented, formatNumber } from '../ui.js';
import { scale, scaleBelow, setRange } from './stage.js';
import { speciesList, scaleLabel, paper, fitting } from './look.js';
import { cssGradient, onPaper, parseColour, toHex } from './colormaps.js';
import { drawWheel, linesLabel } from './picture.js';

function RangeEditor({ shown, close }) {
  const { key, range, whole } = shown, fixed = !!view.value.ranges?.[key], [low, high] = range;
  const set = (a, b) => { if (b > a) setRange(key, [a, b]); };
  return html`<div class="range-editor">
    <strong>Colour scale: ${scaleLabel(key)}</strong>
    <${Segmented} label="Range of the colours" value=${fixed ? 'fixed' : 'auto'} onChange=${(v) => setRange(key, v === 'fixed' ? [low, high] : null)}
      options=${[{ value: 'auto', label: 'Automatic', tip: 'Follows the values: grows at once, shrinks slowly' }, { value: 'fixed', label: 'Fixed', tip: 'Stays as it is, to compare pictures' }]} />
    <div class="row"><label class="field"><span class="label">From</span><${NumberField} value=${low} integer=${whole} onChange=${(v) => set(v, high)} /></label>
      <label class="field"><span class="label">To</span><${NumberField} value=${high} integer=${whole} onChange=${(v) => set(low, v)} /></label></div>
    <p class="hint">Values outside the range get the colour at the end of the scale.</p>
    <${Button} size="small" onClick=${close}>Done<//></div>`;
}

function Wheel({ size = 30 }) {
  const ref = useRef(null), light = paper.value;
  useEffect(() => { const canvas = ref.current, r = Math.min(3, devicePixelRatio || 1); canvas.width = canvas.height = size * r; const ctx = canvas.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0); ctx.clearRect(0, 0, size, size); drawWheel(ctx, size / 2, size / 2, size / 2, light); }, [light, size]);
  return html`<canvas class="wheel" ref=${ref} style=${{ width: `${size}px`, height: `${size}px` }} aria-hidden="true"></canvas>`;
}

export function Legend() {
  const shown = scale.value, below = scaleBelow.value; if (!shown || !fitting.value || !info.value) return null;
  return html`<div class="legends">${below && html`<${Key} shown=${below} />`}<${Key} shown=${shown} /></div>`;
}

function Key({ shown }) {
  const now = fitting.value;
  if (shown.type === 'lines' || shown.type === 'arrows') return html`<div class="legend"><span class="words">${linesLabel(shown)}</span></div>`;
  if (shown.type === 'species') {
    return html`<div class="legend species">${speciesList.value.map((s, i) => (now.species === null || now.species === i) && html`<span class="key" key=${i}><i style=${{ background: paper.value ? toHex(onPaper(parseColour(s.color))) : s.color }}></i>${s.name}</span>`)}</div>`;
  }
  if (shown.type === 'wheel') {
    const up = now.d === 3 ? ' Up is lighter, down is darker.' : '';
    const tip = shown.range ? `The colour is the direction of the net movement; ${paper.value ? 'strong colours mean' : 'bright means'} that more cells move the same way (up to ${formatNumber(shown.range[1], 3)}). Grey: cells, but no net movement.` : 'The colour is the direction in which a cell will move. Resting cells are light grey.';
    return html`<div class="legend" data-tip=${tip + up}>
      <${Wheel} /><span class="words">${shown.range ? 'direction of the net flux' : 'direction of the cell'}</span>
      ${shown.range && html`<span class="key"><i style=${{ background: paper.value ? '#ccd4d9' : '#2b373e' }}></i>no net flux</span>`}</div>`;
  }
  const { key, colours, range } = shown, fixed = !!view.value.ranges?.[key];
  return html`<${Popover} align="end" button=${({ open, toggle }) => html`<button type="button" class="legend bar" aria-expanded=${open} onClick=${toggle} data-tip=${open ? null : 'Set the range of the colours'}>
      <span class="words">${scaleLabel(key)}${fixed && html` <em>fixed</em>`}</span>
      <span class="num low">${formatNumber(range[0], 3)}</span><span class="ramp" style=${{ background: cssGradient(colours) }}></span><span class="num high">${formatNumber(range[1], 3)}</span></button>`}>
    ${(close) => html`<${RangeEditor} shown=${shown} close=${close} />`}<//>`;
}
