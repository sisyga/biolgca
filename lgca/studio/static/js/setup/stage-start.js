// "Start from what the view shows now": the cells of the picture on view (and the fields that rules have
// changed) become the starting state of the model. The server keeps the arrays and gives references to them.
import { doc, info, edit } from '../store.js';
import { api, send } from '../connection.js';
import { touched } from '../view/tools/brush.js';
import { toast } from '../ui.js';
import { GEOMETRIES, channelCount, dimsOf, nodesOf, pdeOf, restOf } from './model.js';

const NAMES = [[Uint8Array, 'uint8'], [Uint16Array, 'uint16'], [Uint32Array, 'uint32'], [Float64Array, 'float64']];
const base64 = (bytes) => { let text = ''; for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768)); return btoa(text); };

/** An array as a project file holds it: `[reference, entry]`, the reference with the hash of its content. */
async function pack(data, shape, dtype = NAMES.find(([type]) => data instanceof type)[1]) {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
  const head = new TextEncoder().encode(`${dtype}(${shape.join(', ')}${shape.length === 1 ? ',' : ''})`), whole = new Uint8Array(head.length + bytes.length);
  whole.set(head); whole.set(bytes, head.length);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', whole));
  const key = [...digest].map((byte) => byte.toString(16).padStart(2, '0')).join('').slice(0, 24);
  const packed = await new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer();
  return [{ $array: key, shape: [...shape], dtype }, { dtype, shape: [...shape], zlib: base64(new Uint8Array(packed)) }];
}

/** Hands arrays to the server, which then knows them by their references: `nodes` and `fields` from `pack`. */
async function deliver(model, nodes, fields = []) {
  const arrays = Object.fromEntries([nodes, ...fields.map(([, item]) => item)].map(([reference, entry]) => [reference.$array, entry]));
  const carrier = { format: 'biolgca-studio', version: 1, studio: {}, arrays, model: { ...model, dynamics: { operators: [] }, state: { ...model.state, traits: {}, nodes: nodes[0], fields: Object.fromEntries(fields.map(([name, [reference]]) => [name, reference])) } } };
  await api('open?name=stage.biolgca.json', { raw: JSON.stringify(carrier) });
}
function begin(label, nodes, fields = [], traits = {}) {
  edit(label, (draft) => {
    const next = draft.model.state;
    if (nodes) Object.assign(next, { nodes: nodes[0], density: null, initializer: null });
    for (const [name, [reference]] of fields) next.fields[name] = reference;
    if (nodes) for (const [name, value] of Object.entries(next.traits)) if (value?.$array) next.traits[name] = 1;
    if (nodes) for (const [name, value] of Object.entries(traits)) if (name in next.traits) next.traits[name] = value;
  });
}

/** What the running model holds now becomes its start: the cells, and these fields. Answers `{count, step}`. */
export async function keepAsStart(label, { cells = true, fields = [] } = {}) {
  const now = await send('capture', { cells, fields });
  begin(label, now.nodes && [now.nodes], Object.entries(now.fields).map(([name, reference]) => [name, [reference]]), now.traits);
  return now;
}

export async function startFromStage() {
  const { model } = doc.peek(), { state } = model, known = info.peek()?.fields ?? [];
  const changed = Object.keys(state.fields).filter((name) => known.some((item) => item.name === name && ((!item.vector && pdeOf(model, name)) || touched.has(name))));
  const { count, step } = await keepAsStart('Start from the view', { fields: changed });
  toast(`Start: the ${count} cells of step ${step}`);
}

/** One cell of the first type in the middle: exactly one, also where the number of cells in a region is random. */
export async function startWithOneCell() {
  const { model } = doc.peek(), { state } = model, dims = dimsOf(model.space), K = channelCount(model), species = state.identity_based ? 1 : state.n_species;
  const cells = new Uint8Array(nodesOf(model.space) * species * K);
  const node = dims.reduce((index, n) => index * n + Math.floor(n / 2), 0);
  cells[node * species * K + (restOf(state) ? GEOMETRIES[model.space.geometry].v : 0)] = 1;
  const nodes = await pack(cells, species > 1 ? [...dims, species, K] : [...dims, K], state.volume_exclusion ? 'bool' : 'uint8');
  await deliver(model, nodes);
  begin('Start: one cell', nodes);
}
