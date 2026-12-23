// "One step, slowly": one time step taken apart. The server computes it on a copy of the model and sends the
// lattice before, after every rule, and after the cells have moved; the film strip walks through them.
import { html, useEffect, useRef } from '../../lib.js';
import { doc, info, status, frame, ruleById, catalogue } from '../../store.js';
import { send, pause } from '../../connection.js';
import { Button, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { anatomy, inspected } from './state.js';
import { mark } from './marks.js';
import { changes, movers, speciesOf } from './sensing.js';
import { nodeCount, nodeName } from './geometry.js';
import { NodeGlyph } from './nodedrawing.js';
import { back, onLookBack } from './past.js';

const PACE = 2400;          // ms per picture of the film
const TYPES = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, i8: BigInt64Array, int64: BigInt64Array };
const spaced = (n) => n.toLocaleString('en').replace(/,/g, '\u202f');
const cells = (n) => `${spaced(n)} ${n === 1 ? 'cell' : 'cells'}`;

function decode({ counts, dtype }) {
  const text = atob(counts), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i += 1) bytes[i] = text.charCodeAt(i);
  const values = new (TYPES[String(dtype).replace(/[<|=]/, '')] || Uint8Array)(bytes.buffer);
  return values instanceof BigInt64Array ? Uint32Array.from(values, Number) : values;
}

// ---------------------------------------------------------------- in words

/** What kind of thing a rule does, for the line under the pictures. */
const DOES = {
  field: 'This rule changes a field and leaves the cells alone.',
  reorientation: 'Every cell looks at its surroundings and picks a channel. It stays on its node; only its direction changes.',
  phenotype_switch: 'Cells change their type or traits. No cell is born, dies or leaves its node.',
  birth_death: 'Cells divide or die. New cells appear on the node of their mother.',
};

function describe(stages, index, lattice) {
  const now = stages[index];
  if (index === 0) return { title: 'Before', count: cells(now.total), text: 'The lattice at the start of the step. Everything that follows happens within one time step.' };
  const before = stages[index - 1];
  if (now.moves) {
    const { moving, resting } = movers(before.frame.counts, lattice), lost = before.total - now.total;
    return { title: 'Move', count: `${cells(moving)} moved`, text: `Every cell in a moving channel goes one node in the direction of its channel${resting ? `; ${cells(resting)} in rest channels ${resting === 1 ? 'stays' : 'stay'}` : ''}. No rule decides here.${lost > 0 ? ` ${cells(lost)} left the lattice at its edge.` : ''}` };
  }
  const found = changes(before.frame.counts, now.frame.counts, lattice), kind = lattice.operators.find((item) => item.id === now.operator)?.kind, parts = [];
  const add = (n, what) => { if (n) parts.push(`${parts.length ? spaced(n) : cells(n)} ${what}`); };
  add(found.born, 'born'); add(found.died, 'died'); add(found.switched, 'changed type');
  // a birth and a death at one node look like a cell that turned; name turns only where they are more than that
  if (found.turned > found.born + found.died) add(found.turned, 'turned');
  if (now.fields.length && !parts.length) parts.push(`${now.fields.join(', ')} changed`);
  const none = lattice.identity_based && now.changed.length ? `cells changed at ${now.changed.length} ${now.changed.length === 1 ? 'node' : 'nodes'}` : 'nothing changed';
  return { title: now.title, count: parts.join(', ') || none, text: now.summary || DOES[kind] || 'This rule changes the cells.' };
}

const titleOf = (raw) => {
  const rule = raw.operator ? ruleById(raw.operator) : null;
  return rule?._label || raw.title || catalogue.value?.rules?.find((item) => item.name === raw.name)?.title || raw.name;
};

// ------------------------------------------------------------ open and close

/** Take the next step apart and show its first picture. */
export async function openAnatomy() {
  if (anatomy.value?.loading) return;
  anatomy.value = { loading: true };
  if (status.value.playing) await pause();
  back();
  try {
    const answer = await send('anatomy'), lattice = info.value, live = frame.value;
    const stages = answer.stages.map((raw, index) => {
      const counts = decode(raw);
      const moves = raw.name === 'propagation';
      let total = 0; for (let i = 0; i < counts.length; i += 1) total += counts[i];
      return { operator: raw.operator, title: titleOf(raw), summary: raw.summary, moves, fields: raw.fields || [], changed: raw.changed || [], total,
        frame: { frame: -1000 - index, glide: moves, step: status.value.step, run: lattice.run, past: true, anatomy: index, counts, shape: raw.shape, fields: live?.fields ?? {}, traits: live?.traits ?? {}, traitValues: {}, bytes: 0 } };
    });
    stages.forEach((item, index) => Object.assign(item, describe(stages, index, lattice)));
    anatomy.value = { stages, index: 0, playing: true, step: status.value.step, run: lattice.run, follow: interesting(stages, lattice), crop: occupied(stages, lattice) };
  } catch (error) {
    anatomy.value = null;
    if (error.status !== 0) toast(`The step could not be taken apart: ${error.message}`, { level: 'error' });
  }
}

export function closeAnatomy() {
  if (!anatomy.value) return;
  anatomy.value = null; mark('anatomy', null); mark('follow', null); stage.show(null);
}
onLookBack(() => closeAnatomy());
const go = (index) => { const { stages } = anatomy.value; anatomy.value = { ...anatomy.value, index: Math.max(0, Math.min(stages.length - 1, index)), playing: false }; };

/** The node where most happens in this step: a good one to follow. */
function interesting(stages, lattice) {
  const nodes = nodeCount(lattice.dims), score = new Float32Array(nodes), size = lattice.n_species * lattice.K;
  for (const item of stages.slice(1)) for (const node of item.changed) score[node] += 1;
  const first = stages[0].frame.counts;
  let best = 0;
  for (let node = 0; node < nodes; node += 1) {
    let n = 0; for (let i = node * size; i < (node + 1) * size; i += 1) n += first[i];
    score[node] += n ? 0.6 + 0.3 * Math.min(n, 4) / 4 : 0;
    if (score[node] > score[best]) best = node;
  }
  return best;
}

/** The part of a flat lattice with cells in it, with a margin: `[x, y, width, height]`. */
function occupied(stages, { dims, n_species: S, K }) {
  const [w, h = 1] = dims, size = S * K, depth = nodeCount(dims) / (w * h);
  let [x0, y0, x1, y1] = [w, h, -1, -1];
  for (const { frame: { counts } } of [stages[0], stages.at(-1)]) for (let i = 0; i < counts.length; i += 1) if (counts[i]) {
    const column = Math.floor(i / size / depth), x = Math.floor(column / h), y = column % h;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return [0, 0, w, h];
  x0 = Math.max(0, x0 - 2); y0 = Math.max(0, y0 - 2); x1 = Math.min(w - 1, x1 + 2); y1 = Math.min(h - 1, y1 + 2);
  return [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
}

// ------------------------------------------------------------------- pictures

const rgb = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));

/** The lattice small: cells in their colours, with the nodes that changed at full strength. */
function Thumbnail({ stage: item, first, lattice, colours, crop }) {
  const canvas = useRef(null);
  useEffect(() => {
    const { dims, n_species: S, K } = lattice, size = S * K, rows = dims[1] ?? 1, depth = nodeCount(dims) / (dims[0] * rows), [x0, y0, w, h] = crop;
    const image = new ImageData(w, h), changed = new Set(item.changed), paint = colours.map(rgb), full = lattice.volume_exclusion ? K : Math.max(3, lattice.capacity || K);
    for (let x = 0; x < w; x += 1) for (let y = 0; y < h; y += 1) {
      const colour = [0, 0, 0]; let any = 0, hit = false;
      for (let z = 0; z < depth; z += 1) {
        const node = ((x + x0) * rows + y + y0) * depth + z;
        if (changed.has(node)) hit = true;
        for (let s = 0; s < S; s += 1) for (let i = 0; i < K; i += 1) { const n = item.frame.counts[node * size + s * K + i]; if (n) { any += n; for (let c = 0; c < 3; c += 1) colour[c] += n * paint[s][c]; } }
      }
      const strength = any ? Math.min(1, 0.4 + 0.6 * (any / (full * Math.sqrt(depth)))) * (first || hit ? 1 : 0.32) : 0, at = 4 * ((h - 1 - y) * w + x);
      for (let c = 0; c < 3; c += 1) image.data[at + c] = any ? (colour[c] / any) * strength + 10 * (1 - strength) : hit ? 58 : 10 + 4 * c;
      image.data[at + 3] = 255;
    }
    canvas.current.width = w; canvas.current.height = h;
    canvas.current.getContext('2d').putImageData(image, 0, 0);
  }, [item, colours.join()]);
  const flat = lattice.dims.length === 1, ratio = flat ? 1 : (crop[2] / crop[3]) / (lattice.geometry === 'hex' ? 0.866 : 1);
  return html`<canvas ref=${canvas} class="thumb" style=${ratio >= 1 ? { width: '60px', height: flat ? '14px' : `${60 / ratio}px` } : { height: '60px', width: `${60 * ratio}px` }} aria-hidden="true"></canvas>`;
}

/** The film strip under the lattice. */
export function Anatomy() {
  const film = anatomy.value, lattice = info.value, list = useRef(null);
  const { stages, index, playing } = film || {};
  useEffect(() => {
    if (!stages) return;
    const item = stages[index];
    stage.show(item.frame);
    mark('anatomy', item.moves || index === 0 || item.changed.length > 0.6 * nodeCount(lattice.dims) ? null : item.changed, '#ffd166', 1.25);
    list.current?.children[index]?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [stages, index]);
  const own = inspected.value;
  useEffect(() => { mark('follow', stages && own === null && lattice.dims.length < 3 ? [film.follow] : null, '#ffffff'); }, [stages, own]);
  useEffect(() => {
    if (!playing) return undefined;
    const timer = setTimeout(() => { const now = anatomy.value; if (now?.stages) anatomy.value = now.index + 1 < now.stages.length ? { ...now, index: now.index + 1 } : { ...now, playing: false }; }, PACE);
    return () => clearTimeout(timer);
  }, [playing, index]);
  useEffect(() => { if (film?.stages && (lattice?.run !== film.run || status.value.playing)) closeAnatomy(); }, [lattice, status.value.playing]);
  if (!film || !lattice) return null;
  if (film.loading) return html`<section class="tool-panel film over"><p class="hint">Taking the next step apart…</p></section>`;
  const last = stages.length - 1, colours = speciesOf(doc.value, lattice.n_species).map((item) => item.color), size = lattice.n_species * lattice.K, node = inspected.value ?? film.follow;
  const key = (event) => {
    const turn = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (turn) { event.preventDefault(); event.stopPropagation(); go(index + turn); list.current?.querySelectorAll('.picture')[anatomy.value.index]?.focus(); }
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); closeAnatomy(); }
  };
  return html`<section class="tool-panel film over" aria-label="One step, slowly" onKeyDown=${key}>
    <header><${Icon} name="footprints" size=${16} /><h3>One step, slowly</h3><span class="hint">from step <span class="num">${film.step}</span> to <span class="num">${film.step + 1}</span>, on a copy of the model</span><span class="grow"></span>
      <${Button} kind="ghost" size="small" icon="chevron-left" tip="Previous picture (←)" disabled=${index === 0} onClick=${() => go(index - 1)} />
      <${Button} kind="ghost" size="small" icon=${playing ? 'pause' : 'play'} tip=${playing ? 'Stop the film' : 'Play the film'} onClick=${() => { anatomy.value = { ...film, playing: !playing, index: !playing && index === last ? 0 : index }; }} />
      <${Button} kind="ghost" size="small" icon="chevron-right" tip="Next picture (→)" disabled=${index === last} onClick=${() => go(index + 1)} />
      <${Button} kind="ghost" size="small" icon="x" tip="Close, back to the running model" onClick=${closeAnatomy} /></header>
    <ol class="strip scroll" ref=${list}>${stages.map((item, i) => html`<li key=${i}><button type="button" class="picture" aria-current=${i === index ? 'step' : undefined} autofocus=${i === 0} onClick=${() => go(i)}>
        <span class="pictures"><${Thumbnail} stage=${item} first=${i === 0} lattice=${lattice} colours=${colours} crop=${film.crop} />
          ${node !== null && lattice.dims.length < 3 && html`<${NodeGlyph} info=${lattice} counts=${item.frame.counts.subarray(node * size, (node + 1) * size)} colours=${colours} size=${60} />`}</span>
        <span class="name"><span class="num">${i === 0 ? '' : `${i} `}</span>${item.title}</span><span class="count">${item.count}</span></button></li>`)}</ol>
    <p class="caption"><b>${stages[index].title}.</b> ${stages[index].text}${index > 0 && stages[index].changed.length > 0 && !stages[index].moves ? html` <span class="hint">Outlined: the ${stages[index].changed.length === 1 ? 'node' : `${stages[index].changed.length} nodes`} where something changed.</span>` : null}
      ${lattice.dims.length < 3 && index === 0 ? html` <span class="hint">The ${lattice.geometry === 'hex' ? 'hexagons follow' : 'small drawings follow'} the node ${nodeName(node, lattice.dims)}, outlined in white; look at another one with <b>I</b>.</span>` : null}</p></section>`;
}
