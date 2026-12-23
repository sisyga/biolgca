// The view follows the model: when it gains cell types, a field or a trait, the view shows them, unless the user
// has chosen a view for this model; then only the button of the new mode carries a dot.
import { effect, signal, untracked } from '../lib.js';
import { doc, info, view, setView } from '../store.js';
import { DIMENSIONS } from './renderer/geometry.js';

/** Modes with something new to show that nobody has looked at yet. */
export const fresh = signal([]);

const KEYS = ['mode', 'overlay', 'colouring'];
const kept = (from) => Object.fromEntries([...KEYS, 'field', 'trait'].map((key) => [key, from[key]]));
let lastDoc = null, lastView = null;
let given = null;      // the settings that the document or this module made; others are the user's choice
let model = null;      // what the model had: {S, fields, traits}
let switched = null;   // {what: 'S' | 'fields', before: settings}, to go back when the change is undone

const things = (now) => ({ S: now.n_species, fields: now.fields.map((f) => f.name), traits: now.traits });
const untouched = () => !!given && KEYS.every((key) => given[key] === view.peek()[key]);
const show = (what, changes) => { switched = { what, before: kept(view.peek()) }; setView(changes); given = kept(view.peek()); };

effect(() => {         // a document is opened: it comes with its settings, both at once
  const now = doc.value, settings = view.value;
  if (now !== lastDoc && settings !== lastView) { given = kept(settings); model = null; switched = null; fresh.value = []; }
  lastDoc = now; lastView = settings;
  const seen = [settings.mode, ['field', 'contours'].includes(settings.overlay) && 'field'];
  untracked(() => { if (fresh.value.some((mode) => seen.includes(mode))) fresh.value = fresh.value.filter((mode) => !seen.includes(mode)); });
});

effect(() => {
  const now = info.value; if (!now) return;
  untracked(() => {
    const was = model, next = things(now); model = next; if (!was) return;
    const gained = { species: next.S > 1 && was.S === 1, fields: next.fields.filter((name) => !was.fields.includes(name)), traits: next.traits.filter((name) => !was.traits.includes(name)) };
    if (switched && untouched() && ((switched.what === 'S' && next.S === 1) || (switched.what === 'fields' && !next.fields.length))) { setView(switched.before); given = kept(view.peek()); switched = null; return; }
    const news = [gained.species && 'species', gained.fields.length && 'field', gained.traits.length && 'trait'].filter(Boolean); if (!news.length) return;
    fresh.value = [...new Set([...fresh.value, ...news])];
    if (!untouched()) return;
    const { mode, overlay } = view.peek(), flat = DIMENSIONS[now.geometry] === 2;
    // cells have the colour of their type already; other modes do not tell the types apart
    if (gained.species && ['density', 'flux'].includes(mode)) show('S', { mode: 'species' });
    else if (gained.fields.length && flat && overlay === 'none' && mode !== 'field') show('fields', { overlay: 'field', field: gained.fields[0] });
  });
});
