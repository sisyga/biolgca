// The legend in the foot of the stage: what the colours mean, with a range that can be typed in.
import { html, useRef, useEffect, useState, effect } from '../lib.js';
import { info, view } from '../store.js';
import { Popover, NumberField, Button, Segmented, formatNumber } from '../ui.js';
import { scale, scaleBelow, setRange, turned } from './stage.js';
import { speciesList, scaleLabel, paper, fitting } from './look.js';
import { cssGradient, onPaper, parseColour, toHex, SPACE } from './colormaps.js';
import { drawWheel, drawBall, linesLabel } from './picture.js';

function RangeEditor({ shown, close }) {
  const { key, range, whole } = shown, fixed = !!view.value.ranges?.[key], [low, high] = range;
  const set = (a, b) => { if (b > a) setRange(key, [a, b]); };
  return html`<div class="range-editor">
    <strong>Colour scale: ${scaleLabel(key)}</strong>
    <${Segmented} label="Range of the colours" value=${fixed ? 'fixed' : 'auto'} onChange=${(v) => setRange(key, v === 'fixed' ? [low, high] : null)}
      options=${[{ value: 'auto', label: 'Automatic', tip: 'Follows the values' }, { value: 'fixed', label: 'Fixed', tip: 'To compare pictures' }]} />
    <div class="row"><label class="field"><span class="label">From</span><${NumberField} value=${low} integer=${whole} onChange=${(v) => set(v, high)} /></label>
      <label class="field"><span class="label">To</span><${NumberField} value=${high} integer=${whole} onChange=${(v) => set(low, v)} /></label></div>
    <p class="hint"></p>
    <${Button} size="small" onClick=${close}>Done<//></div>`;
}

function Wheel({ size = 24 }) {
  const ref = useRef(null), light = paper.value;
  useEffect(() => { const canvas = ref.current, r = Math.min(3, devicePixelRatio || 1); canvas.width = canvas.height = size * r; const ctx = canvas.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0); ctx.clearRect(0, 0, size, size); drawWheel(ctx, size / 2, size / 2, size / 2, light); }, [light, size]);
  return html`<canvas class="wheel" ref=${ref} style=${{ width: `${size}px`, height: `${size}px` }} aria-hidden="true"></canvas>`;
}

/** The directions in space, turning with the lattice. */
function Ball({ size = 26 }) {
  const ref = useRef(null), light = paper.value;
  useEffect(() => effect(() => { const canvas = ref.current, r = Math.min(2, devicePixelRatio || 1), axes = turned.value; if (!axes) return; canvas.width = canvas.height = size * r; const ctx = canvas.getContext('2d'); ctx.setTransform(r, 0, 0, r, 0, 0); drawBall(ctx, size / 2, size / 2, size / 2, light, axes); }), [light, size]);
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
  if (shown.type === 'ball') {
    const tip = `The ball turns with the lattice: cells have the colour of the side they move to. Up is light, down is dark.${shown.range ? ` Greyer: fewer cells move the same way (up to ${formatNumber(shown.range[1], 3)}).` : ''}`;
    return html`<div class="legend" data-tip=${tip}><${Ball} /><span class="words">direction</span>
      <span class="key"><i style=${{ background: toHex(SPACE[paper.value ? 'paper' : 'dark'].even) }}></i>${shown.range ? 'balanced' : 'resting'}</span></div>`;
  }
  if (shown.type === 'wheel') {
    const tip = shown.range ? `${paper.value ? 'Stronger' : 'Brighter'}: more cells move the same way (up to ${formatNumber(shown.range[1], 3)}).` : 'Light grey: resting cells.';
    return html`<div class="legend" data-tip=${tip}>
      <${Wheel} /><span class="words">${shown.range ? 'direction' : 'direction'}</span>
      ${shown.range && html`<span class="key"><i style=${{ background: paper.value ? '#ccd4d9' : '#2b373e' }}></i>balanced</span>`}</div>`;
  }
  const { key, colours, range } = shown, fixed = !!view.value.ranges?.[key];
  return html`<${Popover} align="end" button=${({ open, toggle }) => html`<button type="button" class="legend bar" aria-expanded=${open} onClick=${toggle} data-tip=${open ? null : 'Set the range'}>
      <span class="words">${scaleLabel(key)}${fixed && html` <em>fixed</em>`}</span>
      <span class="num low">${formatNumber(range[0], 3)}</span><span class="ramp" style=${{ background: cssGradient(colours) }}></span><span class="num high">${formatNumber(range[1], 3)}</span></button>`}>
    ${(close) => html`<${RangeEditor} shown=${shown} close=${close} />`}<//>`;
}
