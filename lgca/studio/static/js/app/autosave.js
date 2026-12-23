// The model is kept in the browser: a reload goes on where it was, and so does the next visit. Arrays in a model
// (cells taken from the stage, fields) are references to the server's store, which ends with the server: they are
// kept too, as in a project file, as long as the browser has room for them.
import { batch, computed, effect } from '../lib.js';
import { doc, dirty, status, view, DEFAULT_VIEW, normalizeDocument, openDocument } from '../store.js';
import { api, pushDocument } from '../connection.js';
import { toast } from '../ui.js';
import { loadExamples } from './gallery.js';
import { currentDocument, exampleId, setDialog } from './actions.js';

const KEY = 'studio.autosave', ARRAYS = 'studio.arrays', START = 'studio.start';
const read = (store) => { try { const kept = JSON.parse(store.getItem(KEY)); return kept?.document?.model ? kept : null; } catch { return null; } };

function write() {
  if (!doc.value) return;
  const text = JSON.stringify({ document: currentDocument(), dirty: dirty.value, example: exampleId.value });
  for (const store of [sessionStorage, localStorage]) { try { store.setItem(KEY, text); } catch { /* full or forbidden: the file on disk still counts */ } }
}

const references = (document) => [...new Set([...JSON.stringify(document).matchAll(/"\$array":"([^"]+)"/g)].map((match) => match[1]))].sort().join();
let held = '';
/** Keep the arrays of the model, when it refers to others than before. */
async function writeArrays() {
  if (!doc.value) return;
  const document = currentDocument(), keys = references(document);
  if (keys === held) return;
  held = keys;
  try {
    const { blob } = keys ? await api('export/project', { body: document, blob: true }) : {};
    const text = keys ? JSON.stringify(JSON.parse(await blob.text()).arrays) : null;
    if (held !== keys) return;                                                     // changed again meanwhile
    for (const store of [sessionStorage, localStorage]) { store.removeItem(ARRAYS); if (text) store.setItem(ARRAYS, text); }
  } catch { if (held === keys) held = ''; /* no room, or no server: the project file on disk still counts */ }
}

let timer = 0;
/** Keep the document from now on, and ask before the window is closed with unsaved changes. */
export function startAutosave() {
  effect(() => { void doc.value; void view.value; void dirty.value; void exampleId.value; clearTimeout(timer); timer = setTimeout(() => { write(); writeArrays(); }, 400); });
  const connected = computed(() => status.value.connected);
  let met = false;
  effect(() => {   // another server behind the same window: it needs the arrays before the model can run
    if (!connected.value) return;
    if (met && doc.peek()) whole(doc.peek()).then((state) => { if (state === 'handed') pushDocument({ restart: true }); }).catch(() => {});
    met = true;
  });
  addEventListener('pagehide', write);
  addEventListener('beforeunload', (event) => { write(); if (dirty.value) { event.preventDefault(); event.returnValue = ''; } });
}

/** Show a kept model. `resume`: the server still runs it, so it goes on from the cells it has. */
function restore(kept, { resume }) {
  if (resume) batch(() => { doc.value = normalizeDocument(kept.document); view.value = { ...DEFAULT_VIEW, ...kept.document.studio?.view }; });
  else openDocument(kept.document);
  dirty.value = !!kept.dirty; exampleId.value = kept.example ?? null;
}

/** False if the model refers to arrays that neither the server nor this browser has any more; 'handed' if the server had to be given them. */
async function whole(document) {
  if (!references(document)) return true;
  const complete = () => api('export/project', { body: document, blob: true }).then(() => true, () => false);
  if (await complete()) return true;
  for (const store of [sessionStorage, localStorage]) {
    const arrays = store.getItem(ARRAYS);   // hand them to the new server, as a project file does
    if (arrays && await api('open?name=kept.biolgca.json', { raw: JSON.stringify({ ...document, arrays: JSON.parse(arrays) }) }).then(complete, () => false)) return 'handed';
  }
  return false;
}
/** The id of the example that a document is, or null. */
async function exampleLike(document) {
  const list = await loadExamples().catch(() => []), { title } = document.model.description;
  for (const { id } of list.filter((item) => item.title === title)) {
    const example = await api(`gallery/${encodeURIComponent(id)}`).catch(() => null);
    if (JSON.stringify(example?.model) === JSON.stringify(document.model)) return id;
  }
  return null;
}
const LOST = 'Your last model started from cells or fields that were too large to keep in the browser. Open its project file to go on with it.';

/**
 * The first document of this window: the one it had before a reload, else the model that
 * `biolgca studio` was started with, else the one of the last visit, else the first example.
 * Answers `first` when there was nothing to go on with.
 */
export async function openFirst() {
  const here = read(sessionStorage), last = read(localStorage);
  if (here && await whole(here.document)) { restore(here, { resume: true }); return { first: false }; }
  const start = await api('start');
  // `biolgca studio model.json` names a model; without one the server gives the first example
  const given = JSON.stringify(start.model), example = await exampleLike(start), named = !example, known = localStorage.getItem(START) === given;
  if (named) localStorage.setItem(START, given);
  const continued = last || here;
  if (!continued) { openDocument(start); exampleId.value = example; return { first: !named }; }
  const title = continued.document.model.description?.title || 'your last model';
  if (!(await whole(continued.document))) { openDocument(start); toast(LOST, { level: 'warning', duration: 12000 }); return { first: false }; }
  if (named && !known) {   // started with another model than last time: show that one
    openDocument(start);
    if (continued.dirty) toast(`“${title}” from your last visit has unsaved changes`, { duration: 12000, action: { label: 'Go back to it', onClick: () => restore(continued, { resume: false }) } });
    return { first: false };
  }
  restore(continued, { resume: false });
  toast(`Going on with “${title}” from your last visit`, { duration: 7000, action: { label: named ? 'Open the file again' : 'Start with an example', onClick: () => { if (named) openDocument(start); else setDialog('gallery'); } } });
  return { first: false };
}
