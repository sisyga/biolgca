// State of the interface as signals, and the only functions that change the document.
//
// The document (docs/development/studio.md) is immutable: `edit` works on a copy and replaces it, keeps the
// old one for undo and sends the new one to the server. The running model follows the document.
import { signal, computed, batch } from './lib.js';

/** `GET /api/catalogue`: rules, cues, blocks, lattices. Null until loaded. */
export const catalogue = signal(null);
/** The document, or null before the first one is opened. Never change it in place. */
export const doc = signal(null);
/** What the server says about the running model (`info`), or null. */
export const info = signal(null);
/** `{connected, refused (the server has another token now), playing, step, steps_per_second, recording, busy}` of the running model. */
export const status = signal({ connected: false, playing: false, step: 0, steps_per_second: 0, recording: false, busy: false });
/** What is wrong with the document: `{level, message, operator: id or null, path}`. */
export const problems = signal([]);
/** The latest frame: `{frame, step, run, counts, dims, fields, traits, trait_values}` (js/connection.js); from the graphics card
 *  also `bits`, from which `counts` are made when somebody asks (view/renderer/packed.js). */
export const frame = signal(null);
/** Playback: model steps per frame and frames per second (0: as fast as possible). */
export const speed = signal({ steps_per_frame: 1, fps: 12 });

/** What the window shows. `screen` is 'model' or 'builder'; the builder edits the rule `builder.id`. */
export const ui = signal({
  screen: 'model', tab: 'rules', builder: null, dialog: null, right: true, drawing: null, network: false,
  theme: localStorage.getItem('studio.theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
});
/** The block editor takes the whole window, so a side panel that lay over the lattice of a small window closes. */
export const setUi = (changes) => { ui.value = { ...ui.value, ...(changes.screen === 'builder' ? { drawer: null } : {}), ...changes }; };

/** The view settings; saved in the document without counting as a change of the model. */
export const DEFAULT_VIEW = {
  mode: 'cells',          // density | flux | flow | cells | species | field | trait (js/view)
  species: null,          // density of one species, or null for all
  field: null, trait: null, axes: true,
  background: 'dark',     // dark: the ground of the design, which is dark in most | bright: white, for print
  overlay: 'none',        // none | field | contours (of the field) | arrows (of the flux)
  smooth: false,          // heat maps between the nodes too
  colouring: 'species',   // of the cells: species | direction | trait
  colormaps: {},          // name of the colormap per mode, where it is not the usual one
  ranges: {},             // fixed ranges of colour scales: {'density': [0, 6], 'field:oxygen': [0, 1]}
  channels: true,         // channels of the nodes when zoomed in
  glide: true,            // cells move between two steps
  cut: null,              // 3D: {axis: 'x' | 'y' | 'z', at} cuts the box open
  rotate: false,          // 3D: turns slowly
};
export const view = signal({ ...DEFAULT_VIEW });
export const setView = (changes) => { view.value = { ...view.value, ...changes }; };

// ------------------------------------------------------------------ measurements

/** Measurements of the run: `steps` and `values[name]`, arrays that grow; `version` changes with them. */
export const series = { run: -1, steps: [], values: {}, changes: [], version: signal(0) };

// ---------------------------------------------------------------------- document

export const past = signal([]);
const future = signal([]);
export const canUndo = computed(() => past.value.length > 0);
export const canRedo = computed(() => future.value.length > 0);
export const undoLabel = computed(() => past.value.at(-1)?.label);
export const redoLabel = computed(() => future.value.at(-1)?.label);
/** Changed since it was opened or saved. */
export const dirty = signal(false);

let sync = () => {};
/** js/connection.js registers here what sends the document. */
export const onDocumentChange = (send) => { sync = send; };

/**
 * Change the document: `edit('Set density', (d) => { d.model.state.density = 0.3; })`.
 * `merge`: edits with the same key in a row (a slider being dragged) count as one for undo.
 */
export function edit(label, change, { merge = null, restart = false } = {}) {
  const before = doc.value;
  const draft = structuredClone(before);
  const result = change(draft);
  const after = result && typeof result === 'object' && result.model ? result : draft;
  const merged = !!merge && past.value.at(-1)?.merge === merge && !future.value.length;
  batch(() => {
    if (!merged) past.value = [...past.value.slice(-99), { label, merge, doc: before }];
    future.value = [];
    doc.value = after;
    dirty.value = true;
  });
  sync({ restart, merged });
}

/** The next edit starts a new step of undo, e.g. when a slider is let go. */
export function sealEdit() {
  const last = past.value.at(-1);
  if (last?.merge) past.value = [...past.value.slice(0, -1), { ...last, merge: null }];
}

export function undo() {
  const last = past.value.at(-1);
  if (!last) return;
  batch(() => { future.value = [...future.value, { label: last.label, doc: doc.value }]; past.value = past.value.slice(0, -1); doc.value = last.doc; dirty.value = true; });
  sync({});
}
export function redo() {
  const next = future.value.at(-1);
  if (!next) return;
  batch(() => { past.value = [...past.value, { label: next.label, merge: null, doc: doc.value }]; future.value = future.value.slice(0, -1); doc.value = next.doc; dirty.value = true; });
  sync({});
}

/** Show another document (opened, from the gallery, new): the undo history starts anew. */
export function openDocument(next) {
  batch(() => {
    past.value = []; future.value = []; dirty.value = false;
    doc.value = normalizeDocument(next);
    view.value = { ...DEFAULT_VIEW, ...(next.studio?.view || {}) };
    setUi({ screen: 'model', builder: null, dialog: null, drawing: null });
  });
  sync({ restart: true });
}

/** Fills in what a document may leave out, and gives every rule an id. */
export function normalizeDocument(raw) {
  const next = structuredClone(raw);
  const model = next.model;
  model.description = { title: 'Untitled model', details: '', tags: [], ...model.description };
  model.state = { density: null, nodes: null, restchannels: 0, volume_exclusion: true, identity_based: false, n_species: 1,
    capacity: null, initializer: null, parameters: {}, fields: {}, traits: {}, ...model.state };
  model.time = { steps: 100, seed: 1, ...model.time };
  model.dynamics = { operators: [], propagation: 'default', field_updates: 'simultaneous', ...model.dynamics };
  for (const operator of model.dynamics.operators) operator._id ||= newId();
  next.studio = { species: [], view: {}, notes: '', ...next.studio };
  next.studio.species = Array.from({ length: model.state.n_species }, (_, index) => ({ ...defaultSpecies(index, model.state.n_species), ...next.studio.species[index] }));
  return next;
}

export const SPECIES_COLORS = ['#3ddc84', '#ff5d73', '#5aa2ff', '#ffc845', '#d07bff', '#35d6e6', '#ff9a4d', '#b6e34b'];
export const defaultSpecies = (index, count = 1) => ({ name: count === 1 ? 'cells' : `type ${'ABCDEFGH'[index] || index + 1}`, color: SPECIES_COLORS[index % SPECIES_COLORS.length] });

let counter = 0;
export const newId = () => `r${Date.now().toString(36)}${(counter += 1).toString(36)}`;

// ------------------------------------------------------------------- shortcuts to parts

export const rules = computed(() => doc.value?.model.dynamics.operators ?? []);
export const ruleById = (id) => rules.value.find((rule) => rule._id === id);
/** Edit one rule: `editRule(id, 'Set β', (rule) => { rule.parameters.beta = 2; }, {merge: `${id}.beta`})`. */
export function editRule(id, label, change, options) {
  edit(label, (draft) => { const rule = draft.model.dynamics.operators.find((item) => item._id === id); if (rule) change(rule, draft); }, options);
}
/** The four model families of biolgca: classical, nove, ib, nove_ib. */
export const family = computed(() => { const s = doc.value?.model.state; return !s ? null : s.identity_based ? (s.volume_exclusion ? 'ib' : 'nove_ib') : (s.volume_exclusion ? 'classical' : 'nove'); });
export const GEOMETRY = { lin: { d: 1, v: 2 }, square: { d: 2, v: 4 }, hex: { d: 2, v: 6 }, cubic: { d: 3, v: 6 }, moore: { d: 3, v: 26 } };
/** Whether a field of the document is a vector field (one vector per node). */
export function isVectorField(value, dimensions) {
  if (value?.$pattern) return ['direction', 'radial', 'vortex'].includes(value.$pattern);
  return !!value?.$array && value.shape.length > dimensions;
}
export const fieldNames = computed(() => {
  const model = doc.value?.model; if (!model) return { scalar: [], vector: [] };
  const d = GEOMETRY[model.space.geometry]?.d ?? 2, names = Object.keys(model.state.fields);
  return { scalar: names.filter((name) => !isVectorField(model.state.fields[name], d)), vector: names.filter((name) => isVectorField(model.state.fields[name], d)) };
});
export const traitNames = computed(() => [...new Set([...Object.keys(doc.value?.model.state.traits ?? {}), ...(info.value?.traits ?? [])])]);
