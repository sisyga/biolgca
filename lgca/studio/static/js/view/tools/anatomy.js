// "One step, slowly": one time step taken apart. The server computes it on a copy of the model and sends the
// lattice before, after every rule, and after the cells have moved; the film strip walks through them.
import { html, useEffect, useRef } from '../../lib.js';
import { doc, info, status, frame, ruleById, catalogue, view, setView } from '../../store.js';
import { send, pause } from '../../connection.js';
import { Button, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { anatomy, inspected } from './state.js';
import { mark } from './marks.js';
import { changes, movers, speciesOf } from './sensing.js';
import { directionName, nodeCount, nodeName } from './geometry.js';
import { NodeGlyph } from './nodedrawing.js';
import { back, onLookBack } from './past.js';

const PACE = 2600;          // ms per picture of the film
const GLIDE = 1100;         // ms in which the cells move to their neighbours in it
const PANEL = 190;          // px at the lower edge of the stage that the film covers
const TYPES = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, i8: BigInt64Array, int64: BigInt64Array };
const spaced = (n) => n.toLocaleString('en').replace(/,/g, '\u202f');
const cells = (n) => `${spaced(n)} ${n === 1 ? 'cell' : 'cells'}`;

function decode({ counts, dtype }) {
  const text = atob(counts), bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i += 1) bytes[i] = text.charCodeAt(i);
  const values = new (TYPES[String(dtype).replace(/[<|=]/, '')] || Uint8Array)(bytes.buffer);
  return values instanceof BigInt64Array ? Uint32Array.from(values, Number) : values;
}

/** The cells of an identity-based model by label, `{label: Int32Array, node, channel}`, or null. */
function decodeCells(text) {
  if (!text) return null;
  const raw = atob(text), bytes = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
  const all = new Int32Array(bytes.buffer), n = all.length / 3;
  return { label: all.subarray(0, n), node: all.subarray(n, 2 * n), channel: all.subarray(2 * n) };
}
const find = (cells, label) => { const at = cells?.label.indexOf(label) ?? -1; return at < 0 ? null : { node: cells.node[at], channel: cells.channel[at] }; };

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
    return { title: 'Move', count: `${cells(moving)} moved`, text: `Every cell in a moving channel goes one node in the direction of its channel, all at the same time${resting ? `; ${cells(resting)} in rest channels ${resting === 1 ? 'stays' : 'stay'}` : ''}. No rule decides here.${lost > 0 ? ` ${cells(lost)} left the lattice at its edge.` : ''}` };
  }
  // the server knows every single cell of an identity-based model; otherwise the numbers per channel tell
  const seen = changes(before.frame.counts, now.frame.counts, lattice), found = now.events ? { ...seen, ...now.events } : seen, kind = lattice.operators.find((item) => item.id === now.operator)?.kind, parts = [];
  const add = (n, what) => { if (n) parts.push(`${parts.length ? spaced(n) : cells(n)} ${what}`); };
  add(found.born, 'born'); add(found.died, 'died'); add(found.switched, 'changed type');
  // a birth and a death at one node look like a cell that turned; name turns only where they are more than that
  if (now.events ? found.turned : found.turned > found.born + found.died) add(found.turned, 'turned');
  for (const [name, n] of Object.entries(now.events?.traits ?? {})) add(n, `with a new ${name}`);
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
  const before = anatomy.value, shown = before?.shown ?? { mode: view.peek().mode, at: stage.whereabouts() }, close = before?.close ?? localStorage.getItem('studio.film-close') !== '0';
  anatomy.value = { loading: true, shown };
  if (status.value.playing) await pause();
  back();
  try {
    const answer = await send('anatomy'), lattice = info.value, live = frame.value;
    const stages = answer.stages.map((raw, index) => {
      const counts = decode(raw);
      const moves = raw.name === 'propagation';
      let total = 0; for (let i = 0; i < counts.length; i += 1) total += counts[i];
      return { operator: raw.operator, title: titleOf(raw), summary: raw.summary, moves, fields: raw.fields || [], changed: raw.changed || [], total, events: raw.events, cells: decodeCells(raw.cells),
        frame: { frame: -1000 - index, glide: moves && GLIDE, step: status.value.step, run: lattice.run, past: true, anatomy: index, counts, shape: raw.shape, fields: live?.fields ?? {}, traits: live?.traits ?? {}, traitValues: {}, bytes: 0 } };
    });
    stages.forEach((item, index) => Object.assign(item, describe(stages, index, lattice)));
    const same = before?.follow !== undefined && before.follow !== null && before.follow < nodeCount(lattice.dims), follow = same ? (find(stages[0].cells, before.cell)?.node ?? before.follow) : inspected.value ?? interesting(stages, lattice);
    anatomy.value = { stages, index: 0, playing: true, step: status.value.step, run: lattice.run, crop: occupied(stages, lattice), shown, close, ...followed(stages, follow, before?.cell) };
    if (view.peek().mode !== 'cells') setView({ mode: 'cells' });      // the other modes do not show channels
    if (close) approach();
  } catch (error) {
    leave(shown); anatomy.value = null;
    if (error.status !== 0) toast(`The step could not be taken apart: ${error.message}`, { level: 'error' });
  }
}

export function closeAnatomy() {
  if (!anatomy.value) return;
  const { shown } = anatomy.value; anatomy.value = null; leave(shown); mark('anatomy', null); mark('follow', null); stage.show(null);
}
onLookBack(() => closeAnatomy());
/** Back to the mode and the place that the view had before the film. */
function leave(shown) { if (!shown) return; if (view.peek().mode === 'cells' && shown.mode !== 'cells') setView({ mode: shown.mode }); stage.place(shown.at); }
/** The node to follow, and in an identity-based model one of its cells: the one asked for, or the first. */
function followed(stages, node, wish = null) {
  const { cells } = stages[0]; if (!cells) return { follow: node, cell: null };
  const here = Array.from(cells.label).filter((_, i) => cells.node[i] === node);
  return { follow: node, cell: here.includes(wish) ? wish : here[0] ?? null };
}
const approach = () => { const { follow, stages } = anatomy.value; if (follow !== null && stages) stage.focus(follow, { across: info.value.dims.length === 1 ? 12 : 6.5, bottom: PANEL }); };
/** Follow another node, for example one that was clicked. */
const pickNode = (node) => { const now = anatomy.value; if (!now?.stages) return; anatomy.value = { ...now, ...followed(now.stages, node) }; if (inspected.value !== null) inspected.value = node; if (now.close) approach(); };
function toggleClose() {
  const now = anatomy.value, close = !now.close; localStorage.setItem('studio.film-close', close ? '1' : '0'); anatomy.value = { ...now, close };
  if (close) approach(); else stage.fit();
}
/** The running model takes this step, with the same random numbers, and the one after it is taken apart. */
async function nextStep() {
  const film = anatomy.value; if (!film?.stages) return;
  try { await send('step', { n: 1 }); for (let wait = 0; frame.value.step === film.step && wait < 100; wait += 1) await new Promise((resolve) => { setTimeout(resolve, 20); }); } catch (error) { toast(error.message, { level: 'error' }); return; }
  if (anatomy.value === film || anatomy.value?.stages === film.stages) openAnatomy();
}
/** The arrow keys go through the film wherever the focus is; before the stage and the app see them. */
export function onFilmKey(event) {
  if (!anatomy.value?.stages || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key) || event.target.closest?.('.inspector, [role=slider], [role=tab], input')) return;
  const { index, stages } = anatomy.value;
  event.preventDefault(); event.stopPropagation(); go({ ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: stages.length - 1 }[event.key]);
}
const go = (index) => { const { stages } = anatomy.value; anatomy.value = { ...anatomy.value, index: Math.max(0, Math.min(stages.length - 1, index)), playing: false }; };

/** A node where most happens in this step, the one nearest to the middle of the view: a good one to follow. */
function interesting(stages, lattice) {
  const nodes = nodeCount(lattice.dims), score = new Float32Array(nodes), size = lattice.n_species * lattice.K;
  for (const item of stages.slice(1)) for (const node of item.changed) score[node] += 1;
  const first = stages[0].frame.counts;
  const [w, h = 1, depth = 1] = lattice.dims, place = (node) => [Math.floor(node / (h * depth)), Math.floor(node / depth) % h, node % depth];
  const middle = stage.middle(), centre = middle === null ? [w / 2, h / 2, depth / 2] : place(middle);
  const away = (node) => { const at = place(node); return Math.hypot(at[0] - centre[0], at[1] - centre[1], at[2] - centre[2]); };
  let best = 0;
  for (let node = 0; node < nodes; node += 1) {
    let n = 0; for (let i = node * size; i < (node + 1) * size; i += 1) n += first[i];
    score[node] += n ? 0.6 + 0.3 * Math.min(n, 4) / 4 : 0;
    if (score[node] > score[best] || (score[node] === score[best] && away(node) < away(best))) best = node;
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
  const bright = view.value.background === 'bright', changes = stages && index > 0 && !stages[index].moves ? stages[index].changed.length : 0;
  // outlines around nearly every node would only hide the cells
  const outlined = changes > 0 && changes <= (lattice.dims.length > 2 ? 400 : 0.6 * nodeCount(lattice.dims));
  useEffect(() => {
    if (!stages) return;
    const item = stages[index];
    stage.show(item.frame);
    mark('anatomy', outlined ? item.changed : null, bright ? '#b36b00' : '#ffd166', bright ? 1.75 : 1.25);
    list.current?.children[index]?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [stages, index, bright]);
  const own = inspected.value;
  const { follow, cell } = film ?? {}, there = stages ? find(stages[index].cells, cell) : null;
  useEffect(() => {     // the cell takes the outline along when it moves; without identities the place stays
    const node = there?.node ?? follow, dark = view.value.background !== 'bright';
    mark('follow', stages && own !== node ? [node] : null, dark ? '#ffffff' : '#15202a', 2.25);
    const home = stages && stages[index].moves && there && there.node !== follow; mark('follow-home', home ? [follow] : null, dark ? 'rgba(255, 255, 255, .4)' : 'rgba(20, 32, 42, .4)', 1.25);
  }, [stages, index, own, follow, cell]);
  useEffect(() => { if (!stages) return undefined; stage.clicked.value = pickNode; return () => { stage.clicked.value = null; mark('follow-home', null); }; }, [!!stages]);
  useEffect(() => { if (stages && own !== null && own !== follow) pickNode(own); }, [own]);
  useEffect(() => {
    if (!playing) return undefined;
    const timer = setTimeout(() => { const now = anatomy.value; if (now?.stages) anatomy.value = now.index + 1 < now.stages.length ? { ...now, index: now.index + 1 } : { ...now, playing: false }; }, PACE);
    return () => clearTimeout(timer);
  }, [playing, index]);
  useEffect(() => { if (film?.stages && (lattice?.run !== film.run || status.value.playing)) closeAnatomy(); }, [lattice, status.value.playing]);
  if (!film || !lattice) return null;
  if (film.loading) return html`<section class="tool-panel film over"><p class="hint">Taking the next step apart…</p></section>`;
  const last = stages.length - 1, colours = speciesOf(doc.value, lattice.n_species).map((item) => item.color), size = lattice.n_species * lattice.K, node = film.follow;
  const key = (event) => {
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); closeAnatomy(); }
  };
  return html`<section class="tool-panel film over" aria-label="One step, slowly" onKeyDown=${key}>
    <header><${Icon} name="footprints" size=${16} /><h3>One step, slowly</h3><span class="hint">step <span class="num">${film.step}</span> to <span class="num">${film.step + 1}</span></span><span class="grow"></span>
      ${lattice.dims.length < 3 && html`<${Button} kind="ghost" size="small" icon=${film.close ? 'maximize' : 'zoom-in'} tip=${film.close ? 'Show the whole lattice' : 'Go close to one node, to see its channels'} onClick=${toggleClose} />`}
      <${Button} kind="ghost" size="small" icon="chevron-left" tip="Previous picture (←)" disabled=${index === 0} onClick=${() => go(index - 1)} />
      <${Button} kind="ghost" size="small" icon=${playing ? 'pause' : 'play'} tip=${playing ? 'Stop the film' : 'Play the film'} onClick=${() => { anatomy.value = { ...film, playing: !playing, index: !playing && index === last ? 0 : index }; }} />
      <${Button} kind="ghost" size="small" icon="chevron-right" tip="Next picture (→)" disabled=${index === last} onClick=${() => go(index + 1)} />
      <${Button} size="small" icon="skip-forward" tip="The model takes this step; then the next one is taken apart" onClick=${nextStep}>Next step<//>
      <${Button} kind="ghost" size="small" icon="x" tip="Close, back to the running model" onClick=${closeAnatomy} /></header>
    <ol class="strip scroll" ref=${list}>${stages.map((item, i) => html`<li key=${i}><button type="button" class="picture" aria-current=${i === index ? 'step' : undefined} autofocus=${i === 0} onClick=${() => go(i)}>
        <span class="pictures"><${Thumbnail} stage=${item} first=${i === 0} lattice=${lattice} colours=${colours} crop=${film.crop} />
          ${node !== null && lattice.dims.length < 3 && html`<${NodeGlyph} info=${lattice} counts=${item.frame.counts.subarray(node * size, (node + 1) * size)} colours=${colours} size=${60} />`}</span>
        <span class="name"><span class="num">${i === 0 ? '' : `${i} `}</span>${item.title}</span><span class="count">${item.count}</span></button></li>`)}</ol>
    <p class="caption" aria-live="polite"><b>${stages[index].title}: ${stages[index].count}.</b> ${stages[index].text}${changes ? html` <span class="hint">${outlined ? `Outlined: the ${changes === 1 ? 'node' : `${spaced(changes)} nodes`} where something changed.` : `Something changed at ${spaced(changes)} nodes.`}</span>` : null}</p>
    <p class="caption follow"><i class="ring"></i><${Followed} film=${film} lattice=${lattice} /></p></section>`;
}

/** What happens at the node, or to the cell, that is followed. */
function Followed({ film, lattice }) {
  const { stages, index, follow, cell } = film, { velocitychannels: V, n_species: S, K, c } = lattice, size = S * K, solid = lattice.dims.length > 2;
  const channel = (k) => (k >= V ? 'rests' : `heads ${directionName(c[k])}`);
  const others = () => { const { cells: all } = stages[0], here = Array.from(all.label).filter((_, i) => all.node[i] === follow); return here; };
  if (cell !== null) {
    const now = find(stages[index].cells, cell), was = index ? find(stages[index - 1].cells, cell) : null, here = others();
    const text = !now ? (was ? 'died here.' : 'is dead.') : stages[index].moves ? (now.node === was?.node ? 'stayed on its node.' : `moved to ${nodeName(now.node, lattice.dims)}.`) : was && was.channel !== now.channel ? `turned: it now ${channel(now.channel)}.` : `${channel(now.channel)}${index ? ', as before' : ''}.`;
    return html`Cell <b class="num">${cell}</b> ${text} ${here.length > 1 && html`<button type="button" class="link" onClick=${() => { anatomy.value = { ...film, cell: here[(here.indexOf(cell) + 1) % here.length] }; }}>Follow another of the ${here.length} cells here</button>`}<span class="hint"> Click a node to follow its cells.</span>`;
  }
  const counts = (i) => { const part = stages[i].frame.counts.subarray(follow * size, (follow + 1) * size); let moving = 0, resting = 0; part.forEach((n, slot) => { if (slot % K < V) moving += n; else resting += n; }); return { moving, resting, all: moving + resting }; };
  const now = counts(index), was = index ? counts(index - 1) : now, less = now.all - was.all;
  return html`Node ${nodeName(follow, lattice.dims)}: <b class="num">${cells(now.all)}</b>${now.all > 0 && lattice.restchannels > 0 && html`, ${spaced(now.moving)} ${now.moving === 1 ? 'heads' : 'head'} for a neighbour, ${spaced(now.resting)} ${now.resting === 1 ? 'rests' : 'rest'}`}${less !== 0 && html` (${less > 0 ? '+' : '−'}${Math.abs(less)}${stages[index].moves ? ' by moving' : ''})`}. <span class="hint">Click another node to follow it${solid ? '' : '; the small drawings show its channels'}.</span>`;
}
