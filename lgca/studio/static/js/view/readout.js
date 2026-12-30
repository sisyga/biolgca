// The line that says what is at the node under the pointer.
import { html, useState, useEffect, effect } from '../lib.js';
import { info } from '../store.js';
import { formatNumber } from '../ui.js';
import { stage, hovered } from './stage.js';
import { speciesList, fitting, paper } from './look.js';
import { nodeIndices } from './renderer/geometry.js';
import { channelsAt, channelsIn } from './renderer/packed.js';
import { onPaper, parseColour, toHex } from './colormaps.js';

/** What is known about a node in a frame: `{position, cells: [per species], moving, resting, values: [[name, number]]}`. */
export function describeNode(frame, model, index) {
  const { dims, n_species: S, K, velocitychannels: V } = model, [, ly = 1, lz = 1] = dims;
  const position = nodeIndices({ ly, lz }, index).slice(0, dims.length), cells = new Array(S).fill(0); let moving = 0, resting = 0;
  const channels = channelsAt(frame, index, S * K);
  for (let s = 0, slot = 0; s < S; s += 1) for (let k = 0; k < K; k += 1, slot += 1) { const n = channels[slot]; cells[s] += n; if (k < V) moving += n; else resting += n; }
  const values = [];
  for (const [set, name_] of [[frame.fields, (n) => n], [frame.traits, (n) => `mean ${n}`]]) for (const name of Object.keys(set ?? {})) {
    const { data } = set[name], width = data.length / (channelsIn(frame) / (S * K)), v = Array.from(data.subarray(index * width, (index + 1) * width));
    if (v.every(Number.isFinite)) values.push([name_(name), v]);
  }
  return { position, cells, moving, resting, values };
}

export function Readout() {
  const [shown, setShown] = useState(null);
  useEffect(() => {
    let timer = 0, last = 0;
    const update = () => { timer = 0; last = performance.now(); const node = hovered.value, frame = stage.shown.value, model = info.value; setShown(node !== null && frame && model && channelsIn(frame) === model.dims.reduce((a, b) => a * b, 1) * model.n_species * model.K ? describeNode(frame, model, node) : null); };
    const end = effect(() => { void hovered.value; void stage.shown.value; if (!timer) timer = setTimeout(update, Math.max(0, 90 - (performance.now() - last))); });
    return () => { end(); clearTimeout(timer); };
  }, []);
  if (!shown) return html`<div class="readout idle">${fitting.value?.d === 3 ? 'Drag to turn, scroll to zoom' : 'Scroll to zoom, drag to move'}</div>`;
  const total = shown.moving + shown.resting, species = speciesList.value, names = ['x', 'y', 'z'];
  return html`<div class="readout num">
    <span class="at">${shown.position.map((v, i) => html`<b>${names[i]}</b> ${v} `)}</span>
    ${total === 0 ? html`<span>empty</span>` : species.length > 1
      ? shown.cells.map((n, i) => n > 0 && html`<span class="key"><i style=${{ background: paper.value ? toHex(onPaper(parseColour(species[i].color))) : species[i].color }}></i>${n} ${species[i].name}</span>`)
      : html`<span>${total} ${total === 1 ? 'cell' : 'cells'}</span>`}
    ${total > 0 && info.value.restchannels > 0 && html`<span class="weak">${shown.moving} moving, ${shown.resting} resting</span>`}
    ${shown.values.map(([name, v]) => html`<span>${name} ${v.length > 1 ? `(${v.map((x) => formatNumber(x, 3)).join(', ')})` : formatNumber(v[0], 3)}</span>`)}</div>`;
}
