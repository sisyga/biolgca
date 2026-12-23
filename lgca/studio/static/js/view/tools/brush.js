// Drawing on the lattice. A stroke changes what the view shows (`medium`, state.js): the number of cells, their
// direction, single channels, a field or a trait. It covers every node between two pointer events, goes to the
// server in small batches and can be taken back as a whole.
import { signal, effect } from '../../lib.js';
import { info, status, frame } from '../../store.js';
import { send } from '../../connection.js';
import { toast } from '../../ui.js';
import { active, brush, canvasField, keeper, medium, painting, radius, single } from './state.js';
import { mark } from './marks.js';
import { coordinates, disc, line, nodeCount, position } from './geometry.js';
import { built, keepForUndo, painted, restore } from './past.js';
import { fitting } from '../look.js';
import { stage } from '../stage.js';

/** Fields drawn by hand since the model was built: they are part of what the view shows. */
export const touched = new Set();

const BATCH = 50;            // ms between two messages
const POUR = 180;            // ms after which a brush held still over a running model draws again
const KEPT = 5;              // strokes that can be taken back

/** Strokes that can be taken back: `[{snapshot, step}]`. */
export const strokes = signal([]);

let stroke = null, timer = 0, pour = 0, outside = false;   // outside: pressed beside the lattice, the stroke begins at its edge
let wasHeading = null;                                     // a click has no direction: it takes that of the last stroke

/** The type of cells that the brush places: the one on view, or the one chosen. */
export const speciesInHand = () => fitting.value.species ?? Math.min(brush.value.species, info.value.n_species - 1);
/** Cells per node: as chosen, else about half of the channels. */
export const amountInHand = () => brush.value.amount ?? Math.max(1, Math.round(info.value.K / 2));
/** The heading for this view: the number of a velocity channel, or 'stroke'. */
export const headingInHand = () => { const key = medium.value === 'field' ? 'field' : fitting.value.mode, heading = brush.value.headings[key]; return heading !== 'stroke' && info.value.dims.length < 3 && heading < info.value.velocitychannels ? heading : 'stroke'; };
/** The value for the field or trait on view. */
export const valueKey = () => (medium.value === 'field' ? `field:${fitting.value.field}` : `trait:${fitting.value.trait}`);

/** Nodes under the brush at `node`, with their weight (1 in the middle; soft brushes fall off to the rim). */
function footprint(node) {
  const size = radius.value, { nodes, distances } = disc(node, size, info.value), soft = active.value === 'draw' && medium.value === 'field' && !canvasField.value?.vector && brush.value.soft && size > 0;
  return { nodes, weights: distances.map((distance) => (soft ? 0.5 * (1 + Math.cos((Math.PI * distance) / (size + 1))) : 1)) };
}

function preview(node, event) {
  if (node === null || !info.value) mark('brush', null);
  else if (single.value && event?.clientX !== undefined) mark('brush', [node], null, 2, stage.channelAt(event.clientX, event.clientY, node));
  else mark('brush', footprint(node).nodes);
}

/** The messages for the places of a stroke. `places`: nodes, or node * K + channel for single channels. */
function messages(places, weights, heading, fill = true) {
  const { K, c } = info.value, erasing = active.value === 'erase', shown = fitting.value.species, species = speciesInHand();
  if (medium.value === 'channels') {
    const all = single.value ? places : places.flatMap((node) => Array.from({ length: K }, (_, k) => node * K + k));
    return [{ tool: erasing || !fill ? 'clear' : 'fill', nodes: all.map((place) => Math.floor(place / K)), channels: all.map((place) => place % K), species: erasing ? shown ?? eraseType() : species }];
  }
  const nodes = places;
  if (medium.value === 'field') {
    const { name: field, vector } = canvasField.value;
    if (vector) return erasing ? [{ tool: 'field', nodes, field, value: c[0].map(() => 0) }] : heading ? [{ tool: 'field', nodes, field, value: c[0].map((_, axis) => brush.value.strength * (heading[axis] ?? 0)) }] : [];
    const value = erasing ? 0 : valueInHand(); if (weights.every((weight) => weight === 1)) return [{ tool: 'field', nodes, field, value }];
    // a stroke over a model at rest starts from the values before it, so that crossing it twice changes nothing
    const now = (status.value.playing ? frame.value?.fields?.[field] : stroke?.before ?? frame.value?.fields?.[field])?.data;
    return [{ tool: 'field', nodes, field, values: nodes.map((node, i) => { const old = now?.[node] ?? 0; return old + weights[i] * (value - old); }) }];
  }
  if (erasing) return [{ tool: 'erase', nodes, species: shown ?? eraseType(), channels: 'all' }];
  if (medium.value === 'trait') return [{ tool: 'trait', nodes, trait: fitting.value.trait, value: valueInHand() }];
  const cells = { tool: 'set', nodes, species, over: shown, amount: amountInHand() };
  if (medium.value === 'number') return [cells];
  return heading ? [{ ...cells, direction: c[0].map((_, axis) => heading[axis] ?? 0) }] : [];
}
const eraseType = () => { const { eraseSpecies } = brush.value; return eraseSpecies !== null && eraseSpecies < info.value.n_species ? eraseSpecies : null; };
/** The value that the brush gives to the field or trait on view: as chosen, else the largest one there. */
export function valueInHand() {
  const chosen = brush.value.values[valueKey()]; if (chosen !== undefined) return chosen;
  const now = medium.value === 'field' ? frame.value?.fields?.[fitting.value.field] : frame.value?.traits?.[fitting.value.trait];
  return now?.max > 0 ? Number(now.max.toPrecision(2)) : 1;
}
/** The direction of a stroke, as a vector: that of the chosen channel, or the way of the pointer. */
const headingOf = (way) => { const heading = medium.value === 'direction' || canvasField.value?.vector ? headingInHand() : null; return heading === null || heading === 'stroke' ? way : info.value.c[heading]; };

/** A drawn start takes random channels from outside the model: it is built anew after every stroke, with the same numbers. */
const paint = (message) => { if (message.field) touched.add(message.field); return send('paint', keeper.value ? { ...message, fresh: true } : message); };
/** What a stroke leaves to keep: the values of a field, or cells. */
const changed = () => (medium.value === 'field' ? { field: canvasField.value.name } : { erased: active.value === 'erase' });

/** Every node at once: 'fill' does what the brush in hand does, 'empty' what the eraser does. */
export async function fillAll(how) {
  const nodes = Array.from({ length: nodeCount(info.value.dims) }, (_, node) => node), { K, c } = info.value, field = canvasField.value;
  const list = how === 'fill' ? messages(single.value ? nodes.flatMap((node) => Array.from({ length: K }, (_, k) => node * K + k)) : nodes, nodes.map(() => 1), headingOf(wasHeading ?? c[0]))
    : [field ? { tool: 'field', nodes, field: field.name, value: field.vector ? c[0].map(() => 0) : 0 } : { tool: 'erase', nodes, species: null, channels: 'all' }];
  try {
    await keeper.value?.ready();
    for (const message of list) await paint(message);
    await keeper.value?.keep(field ? { field: field.name } : { erased: how === 'empty' });
  } catch (error) { if (error.status !== 0) toast(error.message, { level: 'error' }); }
}

function flush() {
  timer = 0;
  if (!stroke?.pending.size) return;
  const heading = headingOf(stroke.way); if ((medium.value === 'direction' || canvasField.value?.vector) && active.value === 'draw' && !heading) return;   // the stroke has no direction yet
  const mine = stroke, list = messages([...stroke.pending.keys()], [...stroke.pending.values()], heading, stroke.fill);
  stroke.pending = new Map();
  mine.sent = mine.sent.then(() => Promise.all(list.map(paint))).catch((error) => {
    if (!mine.failed && error.status !== 0) toast(error.message, { level: 'error' });
    mine.failed = true;
  });
}
function add(place, weight = 1) { if (!(stroke.done.get(place) >= weight)) { stroke.done.set(place, weight); stroke.pending.set(place, weight); if (!timer) timer = setTimeout(flush, BATCH); } }

/** Single channels: those along the way of the pointer. */
function touch(event) {
  const from = stroke.at ?? event, to = event, steps = Math.max(1, Math.ceil(Math.hypot(to.clientX - from.clientX, to.clientY - from.clientY) / 5));
  for (let i = 1; i <= steps; i += 1) {
    const x = from.clientX + ((to.clientX - from.clientX) * i) / steps, y = from.clientY + ((to.clientY - from.clientY) * i) / steps, node = stage.nodeAt(x, y);
    if (node !== null) add(node * info.value.K + stage.channelAt(x, y, node));
  }
  stroke.at = { clientX: event.clientX, clientY: event.clientY };
}

function dab(node, event) {
  if (node === null || !stroke || stroke.failed) return;
  if (single.value) {
    if (event?.clientX !== undefined) touch(event); else for (let k = 0; k < info.value.K; k += 1) add(node * info.value.K + k);     // from the keyboard: the whole node
    stroke.last = node; return;
  }
  for (const at of line(stroke.last, node, info.value)) { const { nodes, weights } = footprint(at); nodes.forEach((n, i) => add(n, weights[i])); }
  if (stroke.last !== node) {
    const { dims, geometry } = info.value, from = position(coordinates(stroke.last, dims), geometry), to = position(coordinates(node, dims), geometry), way = to.map((value, axis) => value - from[axis]), length = Math.hypot(...way);
    const turned = way.map((value, axis) => value / length + 0.5 * (stroke.way?.[axis] ?? 0)), size = Math.hypot(...turned) || 1;
    stroke.way = turned.map((value) => value / size);
  }
  stroke.last = node;
}

/** A click on a full channel empties it, where a channel holds one cell of a type. */
function fills(node, event) {
  if (!single.value || !info.value.volume_exclusion || event?.clientX === undefined) return true;
  const { K, n_species: S } = info.value; return !frame.value?.counts?.[(node * S + speciesInHand()) * K + stage.channelAt(event.clientX, event.clientY, node)];
}

export const brushTool = {
  name: 'brush', cursor: 'crosshair', get fine() { return single.value; },
  down(node, event) {
    outside = !(event?.button > 0) && node === null;
    if (event?.button > 0 || node === null || !info.value || !medium.value) return;
    // the state before the stroke, for undo; the stroke waits for it
    const ready = keeper.value ? keeper.value.ready() : keepForUndo().then((made) => { if (made) strokes.value = [...strokes.value.slice(1 - KEPT), made]; });
    stroke = { what: changed(), last: node, done: new Map(), pending: new Map(), sent: ready, failed: false, way: null, fill: fills(node, event), before: canvasField.value && frame.value?.fields?.[canvasField.value.name] };
    dab(node, event);
    if (medium.value === 'channels') return;
    let step = status.value.step;   // once per step at most, or drawing would hold up the model
    pour = setInterval(() => { if (stroke && status.value.step !== step && status.value.playing) { ({ step } = status.value); stroke.done.clear(); dab(stroke.last); } }, POUR);
  },
  move(node, event) { preview(node, event); if (outside && node !== null) this.down(node, event); if (stroke) { if (node === null) stroke.gone = true; else { if (stroke.gone) { stroke.last = node; stroke.at = null; stroke.gone = false; } dab(node, event); } } },
  up() {
    clearInterval(pour); outside = false;
    if (!stroke) return;
    wasHeading = stroke.way ??= wasHeading ?? info.value.c[0];
    clearTimeout(timer); flush();
    const mine = stroke; stroke = null;
    if (keeper.value) keeper.value.after(mine.sent, mine.what); else mine.sent.then(painted);
  },
  hover(node, event) { preview(node, event); },
};

/** Take the last stroke back: the state from before it returns, and the run goes on from there. */
export async function undoStroke() {
  const last = strokes.value.at(-1);
  if (!last) return;
  strokes.value = strokes.value.slice(0, -1);
  try { await restore(last.snapshot); } catch (error) { toast(`The stroke cannot be undone: ${error.message}`, { level: 'error' }); }
}

// strokes belong to a model, the outline to a brush in hand
effect(() => { void built.value; strokes.value = []; touched.clear(); });
effect(() => { void medium.value; void single.value; void painting.value; mark('brush', null); });
