// "Start from what is on the stage now": the cells of the picture on view (and the fields that rules have
// changed) become the starting state of the model. The arrays reach the server as those of a project file do.
import { doc, info, frame, edit } from '../store.js';
import { api, want } from '../connection.js';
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

/** The next frame that carries all `fields`. */
function frameWith(fields) {
  const complete = (item) => item?.counts && fields.every((name) => item.fields[name]);
  if (complete(frame.peek())) return Promise.resolve(frame.peek());
  want('setup.stage', { fields });
  return new Promise((resolve, reject) => {
    let stop = () => {};
    const done = (act) => { clearTimeout(timer); queueMicrotask(() => stop()); want('setup.stage', null); act(); };
    const timer = setTimeout(() => done(() => reject(new Error('The state on the stage did not arrive. Try again.'))), 5000);
    stop = frame.subscribe((item) => { if (complete(item)) done(() => resolve(item)); });
  });
}

/** Hands arrays to the server, which then knows them by their references: `nodes` and `fields` from `pack`. */
async function deliver(model, nodes, fields = []) {
  const arrays = Object.fromEntries([nodes, ...fields.map(([, item]) => item)].map(([reference, entry]) => [reference.$array, entry]));
  const carrier = { format: 'biolgca-studio', version: 1, studio: {}, arrays, model: { ...model, dynamics: { operators: [] }, state: { ...model.state, traits: {}, nodes: nodes[0], fields: Object.fromEntries(fields.map(([name, [reference]]) => [name, reference])) } } };
  await api('open?name=stage.biolgca.json', { raw: JSON.stringify(carrier) });
}
function begin(label, nodes, fields = []) {
  edit(label, (draft) => {
    const next = draft.model.state;
    Object.assign(next, { nodes: nodes[0], density: null, initializer: null });
    for (const [name, [reference]] of fields) next.fields[name] = reference;
    for (const [name, value] of Object.entries(next.traits)) if (value?.$array) next.traits[name] = 1;
  });
}

export async function startFromStage() {
  const { model } = doc.peek(), { state } = model;
  const changing = Object.keys(state.fields).filter((name) => pdeOf(model, name) && info.peek()?.fields.some((item) => item.name === name && !item.vector));
  const now = await frameWith(changing), dims = now.shape.slice(0, -2), [species, K] = now.shape.slice(-2);
  const nodes = await pack(now.counts, species > 1 ? [...dims, species, K] : [...dims, K], state.volume_exclusion ? 'bool' : undefined);
  const fields = await Promise.all(changing.map(async (name) => [name, await pack(Float64Array.from(now.fields[name].data), now.fields[name].shape)]));
  await deliver(model, nodes, fields);
  begin('Start from the stage', nodes, fields);
  const cells = now.counts.reduce((sum, n) => sum + n, 0);
  toast(`The model now starts with the ${cells} cells of step ${now.step}.${state.identity_based ? ' Their traits start anew.' : ''}`);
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
