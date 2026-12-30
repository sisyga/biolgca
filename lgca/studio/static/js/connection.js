// The only module that talks to the server: HTTP calls, the WebSocket of the running model, frames.
import { signal, effect, batch } from './lib.js';
import { catalogue, doc, info, status, problems, frame, series, speed, view, onDocumentChange } from './store.js';
import { toast } from './ui.js';
import { withCounts } from './view/renderer/packed.js';

const newSession = () => {
  const id = [...crypto.getRandomValues(new Uint8Array(9))].map((byte) => byte.toString(36)).join('');
  sessionStorage.setItem('studio.session', id);
  return id;
};
let sessionId = sessionStorage.getItem('studio.session') || newSession();
/** The server closes a connection with this code when another tab goes on with its session (a copied tab). */
const TAKEN_OVER = 4409;

// -------------------------------------------------------------------- HTTP

export class StudioError extends Error {
  constructor(error, status) { super(error?.message || `the server answered ${status}`); Object.assign(this, error); this.status = status; }
}

/** `await api('gallery')`, `await api('blocks/check', {body: {...}})`; `blob: true` for files. */
export async function api(path, { method, body, raw, blob, signal: abort } = {}) {
  const response = await fetch(`/api/${path}`, {
    method: method || (body !== undefined || raw !== undefined ? 'POST' : 'GET'),
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : {}, signal: abort,
    body: raw ?? (body !== undefined ? JSON.stringify(body) : undefined), credentials: 'same-origin',
  });
  if (!response.ok) { let detail = null; try { detail = (await response.json()).error; } catch { /* not JSON */ } throw new StudioError(detail, response.status); }
  return blob ? { blob: await response.blob(), name: /filename="([^"]+)"/.exec(response.headers.get('Content-Disposition') || '')?.[1] } : response.json();
}
/** The name of this window's model on the server. */
export const sessionKey = () => sessionId;
/** The URL of a download of the running model, e.g. `sessionUrl('timeseries.csv')`. */
export const sessionUrl = (name) => `/api/session/${sessionId}/${name}`;

// --------------------------------------------------------------- WebSocket

let socket = null, counter = 0, retry = 500;
const waiting = new Map();

/** What goes on whether or not the running model has the last change of the document; the rest waits for it. */
const AT_ONCE = new Set(['sync', 'pause', 'speed', 'subscribe', 'ack']);
/** Send a message and get its answer; rejects with a StudioError if the server refuses. */
export function send(type, fields = {}) {
  if (type === 'pause') pauses += 1;
  const settling = AT_ONCE.has(type) ? null : settle(), before = pauses;
  if (!settling) return post(type, fields);
  return settling.then(() => (type === 'play' && pauses > before ? undefined : post(type, fields)));   // a pause overtook it
}
let pauses = 0;
function post(type, fields) {
  return new Promise((resolve, reject) => {
    if (socket?.readyState !== WebSocket.OPEN) { reject(new StudioError({ message: 'not connected to the server' }, 0)); return; }
    const id = (counter += 1);
    waiting.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, type, ...fields }));
  });
}
const quiet = (promise) => promise.catch((error) => { if (error.status !== 0) toast(error.message, { level: 'error' }); });

export function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws?session=${sessionId}`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => { retry = 500; status.value = { ...status.value, connected: true, refused: false }; subscribed = ''; pushDocument({}); quiet(send('speed', speed.value)); subscribe(); };
  socket.onclose = ({ code }) => {
    if (code === TAKEN_OVER) sessionId = newSession();
    status.value = { ...status.value, connected: false, playing: false };
    // another server at the same address has another token: this window can only be told where to go on
    fetch('/static/icon.svg', { cache: 'no-store' }).then((answer) => { status.value = { ...status.value, refused: answer.status === 403 }; }, () => {});
    for (const { reject } of waiting.values()) reject(new StudioError({ message: 'the connection was lost' }, 0));
    waiting.clear();
    setTimeout(connect, retry); retry = Math.min(retry * 1.6, 8000);
  };
  socket.onmessage = ({ data }) => (typeof data === 'string' ? onMessage(JSON.parse(data)) : onFrame(data));
}

function onMessage(message) {
  if (message.re !== undefined) {
    const call = waiting.get(message.re); waiting.delete(message.re);
    if (message.ok) call?.resolve(message); else call?.reject(new StudioError(message.error, 400));
  } else if (message.type === 'status') {
    const { operators, backend, ...rest } = message;
    status.value = { ...status.value, ...rest };
    if (operators && info.value) info.value = { ...info.value, operators, backend };
  } else if (message.type === 'failed') {
    problems.value = [{ level: 'error', message: message.message, operator: message.operator ?? null, step: message.step }];
    const rule = doc.value?.model.dynamics.operators.find((one) => one._id === message.operator);
    const title = rule && (rule._label || catalogue.value?.rules.find((entry) => entry.name === rule.name)?.title);
    toast(`Step ${message.step} failed${title ? ` in “${title}”` : ''}: ${message.message}`, { level: 'error' });
  } else if (message.type === 'notice') toast(message.message, { level: message.level });
}

// ------------------------------------------------------------------- frames

const TYPES = { u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, i4: Int32Array, f4: Float32Array, f8: Float64Array };
/** Called with every frame, for views that keep a history. Returns a function that ends it. */
export function onEveryFrame(callback) { listeners.add(callback); return () => listeners.delete(callback); }
const listeners = new Set();

function onFrame(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const next = { frame: header.frame, step: header.step, run: header.run, fields: {}, traits: {}, traitValues: {}, bytes: buffer.byteLength };
  for (const [name, meta] of Object.entries(header.arrays)) {
    const size = meta.shape.reduce((product, n) => product * n, 1);
    const array = { data: new TYPES[meta.dtype](buffer, 4 + length + meta.offset, size), shape: meta.shape, min: meta.min, max: meta.max };
    const [kind, label] = name.split(/:(.*)/s);
    if (kind === 'bits') withCounts(Object.assign(next, { bits: array.data, channels: header.channels, shape: [...meta.shape, ...header.channels] })); else if (kind === 'counts') { next.counts = array.data; next.shape = meta.shape; } else if (kind === 'field') next.fields[label] = array;
    else if (kind === 'trait') next.traits[label] = array; else if (kind === 'trait_values') next.traitValues[label] = array;
  }
  socket.send(JSON.stringify({ type: 'ack', frame: header.frame }));
  batch(() => {
    addSeries(header);
    status.value = { ...status.value, step: header.step, playing: header.playing };
    frame.value = next;
  });
  for (const listener of listeners) listener(next);
}

function addSeries({ run, series: added }) {
  if (run !== series.run) Object.assign(series, { run, steps: [], values: {}, changes: [] });
  if (!added?.steps.length) return;
  // steps that come again replace the ones here: all of them after a reconnection, the last one after painting
  let start = series.steps.length;
  while (start && series.steps[start - 1] >= added.steps[0]) start -= 1;
  if (start < series.steps.length) for (const column of [series.steps, ...Object.values(series.values)]) column.length = Math.min(column.length, start);
  series.steps.push(...added.steps);
  for (const [name, values] of Object.entries(added.values)) {
    (series.values[name] ||= new Array(start).fill(null)).push(...values);
  }
  if (series.steps.length > MOST_STEPS) for (const column of [series.steps, ...Object.values(series.values)]) {
    let kept = 0;
    for (let index = 0; index < column.length; index += 2) column[kept++] = column[index];
    column.length = kept;
  }
  series.version.value += 1;
}
/** Measurements kept here; of a longer run every second one goes, as in the History of the server, whose file has more. */
const MOST_STEPS = 400000;

// ------------------------------------------------- the running model follows the document

let timer = 0, sending = null, pending = null, marked = false;
onDocumentChange((options) => pushDocument(options));

/** Send the document soon; the last of several quick changes wins. `merged`: it continues the last step of undo. */
export function pushDocument({ restart = false, merged = false }) {
  pending = { restart: restart || pending?.restart || false };
  if (!merged) marked = false;
  if (timer && !pending.restart) return;  // while a slider moves, send now and then rather than after it
  clearTimeout(timer);
  timer = setTimeout(flush, pending.restart ? 0 : 60);
}
/** Hand over what is pending now; null if the server has it all. Without this, "play" would overtake the last change. */
export function settle() {
  if (timer) { clearTimeout(timer); flush(); }
  return sending;
}
function flush() {
  timer = 0;
  sending ||= (async () => { while (pending && doc.value && socket?.readyState === WebSocket.OPEN) await handOver(); })().finally(() => { sending = null; });
}
async function handOver() {
  const { restart } = pending; pending = null;
  status.value = { ...status.value, busy: true };
  try {
    const answer = await send('sync', { document: doc.value, restart });
    batch(() => { info.value = answer.info; problems.value = (answer.warnings || []).map((message) => (typeof message === 'string' ? { level: 'warning', message, operator: null } : message)); });
    if (!answer.restarted && answer.changed && series.steps.length) {
      if (marked) series.changes.pop();  // a slider that still moves: one mark, which goes along
      series.changes.push(series.steps.at(-1)); series.version.value += 1; marked = true;
    }
  } catch (error) {
    if (error.status !== 0) problems.value = [{ level: 'error', message: error.message, operator: error.operator ?? null, path: error.path ?? null }];
  } finally {
    status.value = { ...status.value, busy: false };
  }
}

// ---------------------------------------------------------------- transport

export const play = () => quiet(send('play'));
export const pause = () => quiet(send('pause'));
export const togglePlay = () => (status.value.playing ? pause() : play());
export const step = (n = speed.value.steps_per_frame) => quiet(send('step', { n }));
export async function reset(seed = 'same') {
  const answer = await quiet(send('reset', { seed }));
  if (answer?.info) info.value = answer.info;
  return answer;
}
export function setSpeed(changes) { speed.value = { ...speed.value, ...changes }; quiet(send('speed', speed.value)); }

/** Which fields and traits the frames carry: those that the view shows, and what panels ask for. */
export const wanted = signal({});  // name of the asker -> {fields, traits, trait_values}
export const want = (who, what) => { wanted.value = { ...wanted.value, [who]: what }; };
let subscribed = '';
function subscribe() {
  if (!info.value) return;
  const { mode, field, trait, overlay } = view.value, asked = Object.values(wanted.value).filter(Boolean);
  const fields = new Set(asked.flatMap((item) => item.fields || [])), traits = new Set(asked.flatMap((item) => item.traits || []));
  if (field && (mode === 'field' || overlay === 'field')) fields.add(field);
  if (trait && mode === 'trait') traits.add(trait);
  const known = new Set(info.value.fields.map((item) => item.name));
  const message = { fields: [...fields].filter((name) => known.has(name)), traits: [...traits].filter((name) => info.value.traits.includes(name)), trait_values: asked.find((item) => item.trait_values)?.trait_values ?? null };
  if (JSON.stringify(message) === subscribed) return;
  subscribed = JSON.stringify(message);
  quiet(send('subscribe', message));
}
effect(() => { void view.value; void info.value; void wanted.value; if (socket?.readyState === WebSocket.OPEN) subscribe(); });

// ---------------------------------------------------------------- downloads

/** Save a file. A page that cannot download by a link, such as the browser version in a frame, sets `studioSave`. */
export function saveBlob(blob, name) {
  if (window.studioSave) return window.studioSave(blob, name);
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
  link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  return undefined;
}
export async function loadCatalogue() { catalogue.value = await api('catalogue'); return catalogue.value; }
