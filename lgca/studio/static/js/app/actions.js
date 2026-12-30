// What the buttons, menus and shortcuts do with files and documents: open, save, export, new, seeds.
import { signal, batch } from '../lib.js';
import { api, saveBlob, sessionKey, sessionUrl, send, settle, play } from '../connection.js';
import { doc, dirty, edit, openDocument, view, info, status, setUi, ui } from '../store.js';
import { toast } from '../ui.js';
import { optional } from './lazy.js';
import { counterpart } from './themes.js';

export const setDialog = (dialog) => setUi({ dialog });
export const openDocumentation = () => window.open('https://biolgca.readthedocs.io', '_blank', 'noopener');

/** The document as it is saved: with the view that is on the screen. */
export const currentDocument = () => ({ ...doc.value, studio: { ...doc.value.studio, view: view.value } });
export const modelTitle = () => doc.value?.model.description.title || 'Untitled model';

// ------------------------------------------------------------- leaving a model

/** Set while the window asks what to do with unsaved changes (dialogs.js shows the question). */
export const leaving = signal(null);
/** True if the present model may be replaced: nothing to lose, saved, or given up by the user. */
export function mayLeave() {
  if (!dirty.value || !doc.value) return Promise.resolve(true);
  return new Promise((resolve) => { leaving.value = { resolve }; });
}

/** Show a document in place of the present one, after asking about unsaved changes. */
export async function replaceDocument(load, { ask = true } = {}) {
  if (ask && !(await mayLeave())) return false;
  try { openDocument(typeof load === 'function' ? await load() : load); return true; } catch (error) {
    toast(`Could not open it: ${error.message}`, { level: 'error' });
    return false;
  }
}

export async function openExample(id, { ask = true, start = true } = {}) {
  const opened = await replaceDocument(() => api(`gallery/${encodeURIComponent(id)}`), { ask });
  if (opened) { exampleId.value = id; if (start) playSoon(); }
  return opened;
}
/** The example on view, to mark it in the gallery. */
export const exampleId = signal(null);

/** Play as soon as the new model is built; an example that stands still says nothing. */
export function playSoon() {
  const run = info.value?.run;
  let tries = 0;
  const timer = setInterval(() => {
    tries += 1;
    if (info.value && (info.value.run !== run || tries > 20) && !status.value.busy) { clearInterval(timer); if (!status.value.playing) play(); }
    if (tries > 100) clearInterval(timer);
  }, 50);
}

// ----------------------------------------------------------------- open

const ACCEPT = '.json,.yaml,.yml,.npz';
export function chooseFile() {
  const input = Object.assign(document.createElement('input'), { type: 'file', accept: ACCEPT });
  input.onchange = () => { if (input.files[0]) openFile(input.files[0]); };
  input.click();
}
export async function openFile(file) {
  if (!/\.(json|ya?ml|npz)$/i.test(file.name)) {
    toast(`“${file.name}” is not a model (.biolgca.json, .json, .yaml).`, { level: 'warning', duration: 7000 });
    return;
  }
  const opened = await replaceDocument(() => api(`open?name=${encodeURIComponent(file.name)}`, { raw: file }));
  if (opened) { exampleId.value = null; toast(`Opened ${file.name}`); }
}

// ----------------------------------------------------------------- save

const failed = (what) => (error) => { toast(`Could not save ${what}: ${error.message}`, { level: 'error' }); return false; };
export const fileStem = () => modelTitle().trim().toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'model';

/** Moves the focus out of a field first, so that what was typed there counts. */
function commitTyping() { if (document.activeElement?.matches?.('input, textarea')) document.activeElement.blur(); }

/** A file of the document; the session adds what ran it. */
async function exported(kind, more) {
  await settle();
  return api(`export/${kind}`, { body: { document: currentDocument(), session: sessionKey(), ...more }, blob: true });
}
export async function saveProject() {
  commitTyping();
  const saved = doc.value;
  return exported('project').then(({ blob, name }) => {
    saveBlob(blob, name || `${fileStem()}.biolgca.json`);
    if (doc.value === saved) dirty.value = false;
    toast('Project saved to Downloads');
    return true;
  }).catch(failed('the project'));
}
export const saveModel = () => exported('model')
  .then(({ blob, name }) => { saveBlob(blob, name || `${fileStem()}.json`); toast('Model file saved to Downloads'); }).catch(failed('the model file'));
/** `repeat`: the run in the window, with what was changed on the way; else the model from its start. */
export const pythonScript = async (repeat) => { const { blob, name } = await exported('python', { repeat }); return { text: await blob.text(), name: name || `${fileStem()}.py` }; };

const SESSION_FILES = {
  'timeseries.csv': { what: 'the measurements', done: 'Measurements saved to Downloads', suffix: '-measurements.csv' },
  'state.npz': { what: 'the cells', done: 'Cells saved to Downloads', suffix: '-state.npz' },
  'recording.npz': { what: 'the recorded run', done: 'Recording saved to Downloads', suffix: '-recording.npz' },
};
/** Data of the running model, as a file. */
export function saveData(name) {
  const { what, done, suffix } = SESSION_FILES[name];
  return fetch(sessionUrl(name), { credentials: 'same-origin' }).then(async (response) => {
    if (!response.ok) { let message = `the server answered ${response.status}`; try { message = (await response.json()).error.message; } catch { /* not JSON */ } throw new Error(message); }
    saveBlob(await response.blob(), `${fileStem()}${name === 'state.npz' ? `-step-${status.value.step}` : ''}${suffix}`); toast(done); return true;
  }).catch(failed(what));
}

const media = () => import('../view/tools/media.js');
/** `{savePicture, openVideoDialog}`: null where the view cannot do it. */
export const loadMedia = async () => ({ savePicture: await optional(media, 'savePicture'), openVideoDialog: await optional(media, 'openVideoDialog') });

export async function record(on, options = {}) {
  try { await send('record', { on, ...options }); return true; } catch (error) { toast(`Recording: ${error.message}`, { level: 'error' }); return false; }
}

// ----------------------------------------------------------------- seeds

/** Start again with another seed. The seed belongs to the document, so that a saved model repeats the
 *  run on the screen; as nothing of the model is lost, it does not count as an unsaved change. */
export function setSeed(seed) {
  const before = dirty.value;
  batch(() => { edit(`Seed ${seed}`, (draft) => { draft.model.time.seed = seed; }, { restart: true, merge: 'seed' }); dirty.value = before; });
}
/** Run the rules with 'numpy', 'fast' (the compiled core) or 'gpu'; the model goes on from where it is. */
export const setEngine = (backend) => edit({ numpy: 'NumPy', fast: 'Compiled core', gpu: 'Graphics card' }[backend], (draft) => { draft.studio = { ...draft.studio, backend }; });
export const newSeed = () => setSeed(1 + Math.floor(Math.random() * 99999));

// ------------------------------------------------------------ jump to a rule

/** Below this width the side panels are drawers over the stage. */
export const isNarrow = () => innerWidth < 1000;
/** Bring a side panel into view: `showSide('left', {tab: 'setup'})`, `showSide('right')`. */
export function showSide(side, changes = {}) {
  setUi({ screen: 'model', drawer: isNarrow() ? side : null, ...(side === 'right' ? { right: true } : {}), ...changes });
}

/** Show the card of a rule in the left panel and let it flash. */
export function showRule(id) {
  showSide('left', { tab: 'rules' });
  let tries = 0;
  const find = () => {
    const card = document.querySelector(`[data-rule="${CSS.escape(id)}"]`);
    if (!card) { if ((tries += 1) < 20) setTimeout(find, 50); return; }
    card.scrollIntoView({ block: 'center', behavior: 'smooth' });
    card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
    setTimeout(() => card.classList.remove('flash'), 1600);
  };
  requestAnimationFrame(find);
}
export const setTheme = (theme) => { localStorage.setItem('studio.theme', theme); setUi({ theme }); };
/** From a dark design to its light counterpart, and back. */
export const toggleTheme = () => setTheme(counterpart(ui.value.theme));
