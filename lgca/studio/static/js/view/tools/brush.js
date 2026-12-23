// The brush: drop cells into the running model, wipe them away, paint a field. A stroke covers every node
// between two pointer events, goes to the server in small batches and can be taken back as a whole.
// The server sets a field to one value per message, so soft edges are painted in a few levels.
import { signal, effect, untracked } from '../../lib.js';
import { doc, info, status, frame } from '../../store.js';
import { send, want } from '../../connection.js';
import { toast } from '../../ui.js';
import { active, brush } from './state.js';
import { mark } from './marks.js';
import { coordinates, disc, line, position } from './geometry.js';
import { speciesOf } from './sensing.js';
import { built, keepForUndo, painted, restore } from './past.js';

const BATCH = 50;            // ms between two messages
const POUR = 180;            // ms after which a brush held still over a running model paints again
const KEPT = 5;              // strokes that can be taken back
const LEVELS = 10;           // values per message round of a soft brush

/** Strokes that can be taken back: `[{snapshot, step, what}]`. */
export const strokes = signal([]);

let stroke = null, timer = 0, pour = 0;

export const isVector = (name) => !!info.value?.fields.find((item) => item.name === name)?.vector;

/** Nodes under the brush at `node`, with their weight (1 in the middle; soft brushes fall off to the rim). */
export function footprint(node, lattice = info.value) {
  const { radius, soft } = brush.value, { nodes, distances } = disc(node, radius, lattice);
  const weights = distances.map((distance) => (active.value === 'field' && soft && radius > 0 ? 0.5 * (1 + Math.cos((Math.PI * distance) / (radius + 1))) : 1));
  return { nodes, weights };
}

const colour = () => (active.value === 'erase' ? '#ff8a80' : active.value === 'field' ? '#ff9f43' : speciesOf(doc.value, info.value.n_species)[brush.value.species]?.color || '#ffffff');
const preview = (node) => mark('brush', node === null || !info.value ? null : footprint(node).nodes, info.value && colour());

/** The messages for some nodes with their weights. */
function messages(nodes, weights, heading) {
  const { species, channels, amount, field, value, mode, soft, angle, strength, eraseSpecies = null } = brush.value;
  if (active.value === 'erase') return [{ tool: 'erase', nodes, species: eraseSpecies < info.value.n_species ? eraseSpecies : null, channels: 'all' }];
  if (active.value === 'cells') return [{ tool: 'add', nodes, species: Math.min(species, info.value.n_species - 1), channels, amount }];
  if (isVector(field)) {
    const turn = (angle * Math.PI) / 180, unit = mode === 'angle' ? [Math.cos(turn), Math.sin(turn), 0] : heading;
    return unit ? [{ tool: 'field', nodes, field, value: Array.from({ length: info.value.c[0].length }, (_, axis) => strength * (unit[axis] ?? 0)) }] : [];
  }
  // a stroke over a model at rest starts from the values before it, so that crossing it twice adds nothing
  const now = (status.value.playing ? frame.value?.fields?.[field] : stroke?.before ?? frame.value?.fields?.[field])?.data;
  if (mode === 'set' && (!soft || !now)) return [{ tool: 'field', nodes, field, value }];
  const wanted = nodes.map((node, i) => (mode === 'add' ? (now?.[node] ?? 0) + weights[i] * value : (now?.[node] ?? 0) + weights[i] * (value - (now?.[node] ?? 0))));
  const low = Math.min(...wanted), size = (Math.max(...wanted) - low) / LEVELS, levels = new Map();
  wanted.forEach((target, i) => { const level = size > 0 ? Math.min(LEVELS - 1, Math.floor((target - low) / size)) : 0; if (!levels.has(level)) levels.set(level, { nodes: [], sum: 0 }); const group = levels.get(level); group.nodes.push(nodes[i]); group.sum += target; });
  return [...levels.values()].map((group) => ({ tool: 'field', nodes: group.nodes, field, value: group.sum / group.nodes.length }));
}

function flush() {
  timer = 0;
  if (!stroke?.pending.size) return;
  const nodes = [...stroke.pending.keys()], weights = [...stroke.pending.values()], mine = stroke, { heading } = stroke;
  if (active.value === 'field' && isVector(brush.value.field) && brush.value.mode !== 'angle' && !heading) return;   // the stroke has no direction yet
  stroke.pending = new Map();
  const list = messages(nodes, weights, heading);
  mine.sent = mine.sent.then(() => Promise.all(list.map((message) => send('paint', message)))).catch((error) => {
    if (!mine.failed && error.status !== 0) toast(error.message, { level: 'error' });
    mine.failed = true;
  });
}

function dab(node) {
  if (node === null || !stroke || stroke.failed) return;
  for (const at of line(stroke.last, node, info.value)) {
    const { nodes, weights } = footprint(at);
    nodes.forEach((n, i) => { if (!(stroke.done.get(n) >= weights[i])) { stroke.done.set(n, weights[i]); stroke.pending.set(n, weights[i]); } });
  }
  if (stroke.last !== node) {
    const { dims, geometry } = info.value, from = position(coordinates(stroke.last, dims), geometry), to = position(coordinates(node, dims), geometry), way = to.map((value, axis) => value - from[axis]), length = Math.hypot(...way);
    stroke.heading = way.map((value, axis) => value / length + 0.5 * (stroke.heading?.[axis] ?? 0));
    const size = Math.hypot(...stroke.heading) || 1; stroke.heading = stroke.heading.map((value) => value / size);
  }
  stroke.last = node;
  if (!timer) timer = setTimeout(flush, BATCH);
}

const WHAT = { cells: 'cells', erase: 'wound', field: 'field' };

export const brushTool = {
  name: 'brush', cursor: 'crosshair',
  down(node, event) {
    if (event?.button || node === null || !info.value) return;
    const { field } = brush.value;
    if (active.value === 'field' && !info.value.fields.some((item) => item.name === field)) { toast('Choose the field to paint first', { level: 'warning' }); return; }
    // the state before the stroke, for undo; the stroke waits for it
    const what = WHAT[active.value], ready = keepForUndo().then((made) => { if (made) strokes.value = [...strokes.value.slice(1 - KEPT), { ...made, what }]; });
    stroke = { last: node, done: new Map(), pending: new Map(), sent: ready, failed: false, heading: null, before: frame.value?.fields?.[field] };
    dab(node);
    let step = status.value.step;   // once per step at most, or painting would hold up the model
    pour = setInterval(() => { if (stroke && status.value.step !== step && status.value.playing && (active.value !== 'field' || brush.value.mode !== 'add')) { ({ step } = status.value); stroke.done.clear(); dab(stroke.last); } }, POUR);
  },
  move(node) { preview(node); if (stroke) { if (node === null) stroke.gone = true; else { if (stroke.gone) { stroke.last = node; stroke.gone = false; } dab(node); } } },
  up() {
    clearInterval(pour);
    if (stroke) { clearTimeout(timer); flush(); stroke.sent.then(painted); stroke = null; }
  },
  hover(node) { preview(node); },
};

/** Take the last stroke back: the state from before it returns, and the run goes on from there. */
export async function undoStroke() {
  const last = strokes.value.at(-1);
  if (!last) return;
  strokes.value = strokes.value.slice(0, -1);
  try { await restore(last.snapshot); } catch (error) { toast(`The stroke cannot be taken back: ${error.message}`, { level: 'error' }); }
}

// strokes belong to a model; the outline to a brush in hand; a field under the brush should be in the frames
effect(() => { void built.value; strokes.value = []; });
effect(() => { if (!['field', 'cells', 'erase'].includes(active.value)) mark('brush', null); });
effect(() => {
  const asked = active.value === 'field' && brush.value.field ? { fields: [brush.value.field] } : null;
  untracked(() => want('brush', asked));
});
